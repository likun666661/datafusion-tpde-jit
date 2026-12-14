//! Rewrite bounded inner equi-joins after DataFusion's physical projection
//! pushdown. Unsupported expressions and joins stay on the native path.
use crate::{
    Plan,
    dpccp::{Graph, Memo},
    freejoin::{Aggregate, FreeJoinExec, Output},
    hypergraph::{Field, Hypergraph, column},
    sip::{Shared, SipFilterExec},
    stats::{ColumnStats, TableStats},
};
use arrow::datatypes::DataType;
use datafusion::{
    common::{JoinType, NullEquality, Result, ScalarValue, config::ConfigOptions},
    functions_aggregate::{count::Count, sum::Sum},
    logical_expr::Operator,
    physical_expr::{
        PhysicalExpr,
        expressions::{BinaryExpr, Column, Literal},
    },
    physical_optimizer::PhysicalOptimizerRule,
    physical_plan::{
        ExecutionPlan, ExecutionPlanProperties, Partitioning, StatisticsArgs, StatisticsContext,
        aggregates::{AggregateExec, AggregateMode},
        coalesce_partitions::CoalescePartitionsExec,
        joins::{HashJoinExec, PartitionMode},
        repartition::RepartitionExec,
        replace_children_if_necessary,
    },
};
use std::{collections::HashMap, sync::Arc};

#[derive(Debug, Clone)]
pub struct CboConfig {
    pub force_wcoj: bool,
    pub eager: bool,
    pub sip: bool,
    pub naive: bool,
    pub misestimate: bool,
    /// Optional analyzed statistics by ordered physical leaf column names.
    pub statistics: HashMap<Vec<String>, TableStats>,
}
impl Default for CboConfig {
    fn default() -> Self {
        Self {
            force_wcoj: false,
            eager: false,
            sip: true,
            naive: false,
            misestimate: false,
            statistics: HashMap::new(),
        }
    }
}
#[derive(Debug, Default)]
pub struct FreeJoinCboRule {
    config: CboConfig,
}

fn aggregates(agg: &AggregateExec, g: &Hypergraph) -> Option<Vec<Aggregate>> {
    if agg.filter_expr().iter().any(Option::is_some)
        || agg.schema().fields().len() != agg.aggr_expr().len()
    {
        return None;
    }
    agg.aggr_expr()
        .iter()
        .enumerate()
        .map(|(i, e)| {
            if e.is_distinct() || !e.order_bys().is_empty() {
                return None;
            }
            let [arg] = e.expressions().try_into().ok()?;
            let schema = agg.schema();
            let dt = schema.field(i).data_type();
            if e.fun().inner().is::<Count>() && *dt == DataType::Int64 {
                return (!arg.downcast_ref::<Literal>()?.value().is_null())
                    .then_some(Aggregate::Count);
            }
            if !e.fun().inner().is::<Sum>() || !matches!(dt, DataType::Int64 | DataType::Float64) {
                return None;
            }
            let field = |x: &Arc<dyn PhysicalExpr>| {
                let f = g.output[column(x)?];
                (g.inputs[f.0].schema().field(f.1).data_type() == dt).then_some(f)
            };
            let (a, b) = if let Some(mul) = arg.downcast_ref::<BinaryExpr>() {
                if *mul.op() != Operator::Multiply {
                    return None;
                }
                (field(mul.left())?, Some(field(mul.right())?))
            } else {
                (field(&arg)?, None)
            };
            Some(Aggregate::Sum(a, b, *dt == DataType::Float64))
        })
        .collect()
}

impl FreeJoinCboRule {
    pub fn new(config: CboConfig) -> Self {
        Self { config }
    }
    fn stats(&self, p: &Plan) -> TableStats {
        let names: Vec<_> = p
            .schema()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect();
        if let Some(s) = self.config.statistics.get(&names) {
            return s.clone();
        }
        let stats = StatisticsContext::new()
            .compute(p.as_ref(), &StatisticsArgs::new())
            .ok();
        let rows = stats
            .as_ref()
            .and_then(|s| s.num_rows.get_value().copied())
            .unwrap_or(100_000);
        let columns = (0..names.len())
            .map(|i| {
                let Some(c) = stats.as_ref().and_then(|s| s.column_statistics.get(i)) else {
                    return ColumnStats {
                        ndv: rows,
                        ..Default::default()
                    };
                };
                let int = |v: &ScalarValue| {
                    if let ScalarValue::Int64(x) = v {
                        *x
                    } else {
                        None
                    }
                };
                let min = c.min_value.get_value().and_then(int);
                let max = c.max_value.get_value().and_then(int);
                let range = min
                    .zip(max)
                    .map(|(l, h)| h.abs_diff(l).saturating_add(1) as usize);
                ColumnStats {
                    ndv: c
                        .distinct_count
                        .get_value()
                        .copied()
                        .or(range)
                        .unwrap_or(rows)
                        .min(rows),
                    min,
                    max,
                    null_fraction: c.null_count.get_value().copied().unwrap_or(0) as f64
                        / rows.max(1) as f64,
                    mcv: vec![],
                }
            })
            .collect();
        TableStats { rows, columns }
    }
    fn binary(&self, g: &Hypergraph, threads: usize) -> Result<Option<Plan>> {
        let stats: Vec<_> = g.inputs.iter().map(|p| self.stats(p)).collect();
        let n = stats.len();
        let all = (1u64 << n) - 1;
        let largest = (0..n).max_by_key(|&i| stats[i].rows).unwrap();
        let mut rows: Vec<_> = stats.iter().map(|s| s.rows as f64).collect();
        if self.config.misestimate {
            for (i, r) in rows.iter_mut().enumerate() {
                *r *= if i == largest { 0.01 } else { 100. };
            }
        }
        let mut graph = Graph::new(rows, self.config.sip);
        for &(Field(a, i), Field(b, j)) in &g.edges {
            graph.edge(a, b, stats[a].selectivity(i, &stats[b], j));
        }
        let memo = if self.config.naive {
            // Start at the fact. Delay the most selective joins, joining
            // dimensions in descending estimated survival order.
            let mut state = HashMap::new();
            let mut used = 1 << largest;
            while used != all {
                let Some(next) = g
                    .edges
                    .iter()
                    .filter_map(|&(a, b)| {
                        let (a, b) = if used & (1 << a.0) != 0 {
                            (a, b)
                        } else {
                            (b, a)
                        };
                        if used & (1 << a.0) == 0 || used & (1 << b.0) != 0 {
                            return None;
                        }
                        let pass =
                            stats[a.0].selectivity(a.1, &stats[b.0], b.1) * stats[b.0].rows as f64;
                        Some((b.0, pass))
                    })
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                else {
                    return Ok(None);
                };
                let build = 1 << next.0;
                state.insert(
                    used | build,
                    crate::dpccp::Entry {
                        build,
                        probe: used,
                        pass: 1.,
                        ..Default::default()
                    },
                );
                used |= build;
            }
            Memo::Sparse(state)
        } else {
            graph.solve()
        };
        if memo.get(all).is_none() {
            return Ok(None);
        }
        let mut builder = Builder {
            g,
            memo,
            threads,
            sip: false,
        };
        let (plan, _) = builder.build(all, &g.output, vec![])?;
        Ok(Some(if builder.sip {
            SipFilterExec::pipeline(plan)
        } else {
            plan
        }))
    }
    fn rewrite(&self, plan: Plan, threads: usize) -> Result<Plan> {
        if let Some(agg) = plan.downcast_ref::<AggregateExec>()
            && matches!(agg.mode(), AggregateMode::Partial | AggregateMode::Single)
            && agg.group_expr().num_group_exprs() == 0
            && !agg.group_expr().has_grouping_set()
            && agg.limit_options().is_none()
            && let Some(g) = Hypergraph::extract(agg.input())
        {
            if g.cyclic() || self.config.force_wcoj {
                if let Some(aggs) = aggregates(agg, &g) {
                    return Ok(Arc::new(FreeJoinExec::new(
                        g.inputs,
                        g.variables,
                        Output::Fused(aggs),
                        agg.schema(),
                        threads,
                        self.config.eager,
                        self.config.sip,
                    )));
                }
            } else if g.inputs.len() >= 3
                && let Some(mut input) = self.binary(&g, threads)?
                && input.schema() == agg.input().schema()
            {
                if *agg.mode() == AggregateMode::Single {
                    input = coalesce(input);
                }
                return replace_children_if_necessary(plan, vec![input]);
            }
        }
        let children = plan
            .children()
            .into_iter()
            .map(|p| self.rewrite(p.clone(), threads))
            .collect::<Result<_>>()?;
        replace_children_if_necessary(plan, children)
    }
}
impl PhysicalOptimizerRule for FreeJoinCboRule {
    fn optimize(&self, plan: Plan, config: &ConfigOptions) -> Result<Plan> {
        let threads = config.execution.target_partitions.clamp(1, 8);
        // A root join has no parent distribution requirements. Preserve
        // projected field order, including repeated output columns.
        if let Some(g) = Hypergraph::extract(&plan) {
            if g.cyclic() || self.config.force_wcoj {
                return Ok(Arc::new(FreeJoinExec::new(
                    g.inputs,
                    g.variables,
                    Output::Rows(g.output),
                    plan.schema(),
                    threads,
                    self.config.eager,
                    self.config.sip,
                )));
            }
            if g.inputs.len() >= 3
                && let Some(input) = self.binary(&g, threads)?
                && input.schema() == plan.schema()
            {
                return Ok(input);
            }
        }
        self.rewrite(plan, threads)
    }
    fn name(&self) -> &str {
        "freejoin_cbo"
    }
    fn schema_check(&self) -> bool {
        true
    }
}

fn coalesce(p: Plan) -> Plan {
    if p.output_partitioning().partition_count() > 1 {
        Arc::new(CoalescePartitionsExec::new(p))
    } else {
        p
    }
}
struct Builder<'a> {
    g: &'a Hypergraph,
    memo: Memo,
    threads: usize,
    sip: bool,
}
impl Builder<'_> {
    fn build(
        &mut self,
        set: u64,
        output: &[Field],
        mut filters: Vec<(Field, Arc<Shared>)>,
    ) -> Result<(Plan, Vec<Field>)> {
        if set.is_power_of_two() {
            let t = set.trailing_zeros() as usize;
            let mut plan = self.g.inputs[t].clone();
            if plan.output_partitioning().partition_count() < self.threads && self.threads > 1 {
                plan = Arc::new(RepartitionExec::try_new(
                    plan,
                    Partitioning::RoundRobinBatch(self.threads),
                )?);
            }
            let fields = (0..plan.schema().fields().len())
                .map(|i| Field(t, i))
                .collect();
            if !filters.is_empty() {
                filters.reverse();
                plan = SipFilterExec::probe(
                    plan,
                    filters.into_iter().map(|(Field(_, i), s)| (i, s)).collect(),
                );
            }
            return Ok((plan, fields));
        }
        let step = self.memo.get(set).unwrap();
        let mut required = output.to_vec();
        let mut edges = vec![];
        for &(a, b) in &self.g.edges {
            let (a, b) = if step.build & (1 << a.0) != 0 {
                (a, b)
            } else {
                (b, a)
            };
            if step.build & (1 << a.0) != 0 && step.probe & (1 << b.0) != 0 {
                edges.push((a, b));
                for f in [a, b] {
                    if !required.contains(&f) {
                        required.push(f);
                    }
                }
            }
        }
        let need = |mask: u64| {
            required
                .iter()
                .copied()
                .filter(|f| mask & (1 << f.0) != 0)
                .collect::<Vec<_>>()
        };
        // Carry the physical key all the way down to its leaf, even
        // through bushy subplans and projected joins.
        let (left_filters, mut right_filters): (Vec<_>, Vec<_>) = filters
            .into_iter()
            .partition(|(f, _)| step.build & (1 << f.0) != 0);
        let (left, mut l) = self.build(step.build, &need(step.build), left_filters)?;
        let mut left = coalesce(left);
        let index = |cols: &[Field], f| cols.iter().position(|&c| c == f).unwrap();
        if step.pass < 1. {
            let (a, b) = edges[0];
            let state = Arc::new(Shared::default());
            left = SipFilterExec::build(left, index(&l, a), state.clone());
            right_filters.push((b, state));
            self.sip = true;
        }
        let (right, r) = self.build(step.probe, &need(step.probe), right_filters)?;
        let col = |p: &Plan, i| {
            Arc::new(Column::new(p.schema().field(i).name(), i)) as Arc<dyn PhysicalExpr>
        };
        let on = edges
            .iter()
            .map(|&(a, b)| (col(&left, index(&l, a)), col(&right, index(&r, b))))
            .collect();
        l.extend(r);
        let projection = output.iter().map(|&f| index(&l, f)).collect();
        let join = HashJoinExec::try_new(
            left,
            right,
            on,
            None,
            &JoinType::Inner,
            Some(projection),
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            false,
        )?;
        Ok((Arc::new(join), output.to_vec()))
    }
}

use crate::exec::{
    AggregateOutput, JitFilterProjectExec, JitFusedFilterAggExec, JitProjectionExec, Kernels,
};
use crate::lower::{input_columns, lower, physical_type};
use arrow::datatypes::DataType;
use datafusion::common::Result;
use datafusion::common::config::ConfigOptions;
use datafusion::common::stats::Precision;
use datafusion::functions_aggregate::{
    average::Avg,
    count::Count,
    min_max::{Max, Min},
    sum::Sum,
};
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_plan::aggregates::{AggregateExec, AggregateMode, GroupClusteringMode};
use datafusion::physical_plan::execution_plan::Boundedness;
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::{
    ExecutionPlan, ExecutionPlanProperties, StatisticsArgs, StatisticsContext,
    replace_children_if_necessary,
};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tpde_aarch64::ir::{Aggregate, AggregateKind, Builder, Op, Program, Sink, Type, Value};
use tpde_aarch64::{CodegenMode, CompiledKernel};

#[derive(Clone, Debug)]
pub struct JitConfig {
    pub mode: CodegenMode,
    pub min_expr_ops: usize,
    pub min_rows_threshold: usize,
    pub force_jit: bool,
    pub bypass_cache: bool,
}

impl Default for JitConfig {
    fn default() -> Self {
        Self {
            mode: CodegenMode::Branchless,
            min_expr_ops: 3,
            min_rows_threshold: 4096,
            force_jit: false,
            bypass_cache: false,
        }
    }
}

#[derive(Debug)]
pub struct JitFusionRule {
    config: JitConfig,
    cache: Mutex<HashMap<(Program, bool), Arc<Kernels>>>,
    compile_ns: AtomicU64,
    compilations: AtomicU64,
}

impl JitFusionRule {
    pub fn new(config: JitConfig) -> Self {
        Self {
            config,
            cache: Mutex::default(),
            compile_ns: AtomicU64::new(0),
            compilations: AtomicU64::new(0),
        }
    }

    pub fn compilation_time(&self) -> Duration {
        Duration::from_nanos(self.compile_ns.load(Ordering::Relaxed))
    }

    pub fn compilations(&self) -> u64 {
        self.compilations.load(Ordering::Relaxed)
    }

    fn kernels(&self, program: Program, source: &dyn ExecutionPlan) -> Option<Arc<Kernels>> {
        let schema = source.schema();
        let mut inputs = vec![
            None;
            program
                .nodes()
                .iter()
                .filter_map(|n| match n.op {
                    Op::Input(i) => Some(i + 1),
                    _ => None,
                })
                .max()
                .unwrap_or(0)
        ];
        for node in program.nodes() {
            if let Op::Input(i) = node.op {
                inputs[i] = Some(node.ty);
            }
        }
        let input_nulls = inputs.iter().zip(schema.fields()).any(|(ty, f)| {
            ty.is_some() && (f.is_nullable() || matches!(f.data_type(), DataType::Dictionary(_, _)))
        });
        let key = (program, input_nulls);
        let mut cache = (!self.config.bypass_cache).then(|| self.cache.lock().unwrap());
        if let Some(entry) = cache.as_ref().and_then(|cache| cache.get(&key)) {
            return Some(Arc::clone(entry));
        }
        let start = Instant::now();
        let fast = CompiledKernel::compile(&key.0, self.config.mode, false).ok()?;
        let nullable = if input_nulls {
            Some(CompiledKernel::compile(&key.0, self.config.mode, true).ok()?)
        } else {
            None
        };
        self.compile_ns
            .fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.compilations.fetch_add(1, Ordering::Relaxed);
        let kernels = Arc::new(Kernels {
            fast,
            nullable,
            inputs,
        });
        if let Some(cache) = &mut cache {
            if cache.len() >= 256 {
                cache.clear();
            }
            cache.insert(key, Arc::clone(&kernels));
        }
        Some(kernels)
    }

    fn worthwhile(&self, program: &Program, source: &dyn ExecutionPlan, fused: bool) -> bool {
        if self.config.force_jit {
            return true;
        }
        let rows = StatisticsContext::new()
            .compute(source, &StatisticsArgs::new())
            .ok()
            .map(|s| s.num_rows);
        if matches!(rows, Some(Precision::Exact(rows)) if rows < self.config.min_rows_threshold) {
            return false;
        }
        if let Sink::Aggregate { keys, .. } = program.sink()
            && keys.len() == 1
            && program.predicate().is_none()
            && matches!(rows, Some(Precision::Exact(rows) | Precision::Inexact(rows)) if rows >= 1_000_000)
        {
            // Guard large unfiltered hash aggregates where the extra table competes with the merge.
            return false;
        }
        fused || program.expression_ops() >= self.config.min_expr_ops
    }

    fn rewrite(&self, plan: Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> {
        // Inspect the whole candidate before replacing descendants so an eligible projection
        // or filter remains available to an aggregate. Rewrite the surviving leaf first.
        if let Some(candidate) = match_candidate(&plan)
            && self.worthwhile(
                &candidate.program,
                candidate.input.as_ref(),
                candidate.fused(),
            )
            && let Some(kernels) = self.kernels(candidate.program, candidate.input.as_ref())
        {
            let input = self.rewrite(candidate.input)?;
            let props = Arc::clone(plan.properties());
            return Ok(match candidate.kind {
                Kind::Projection => Arc::new(JitProjectionExec::new(input, props, kernels)),
                Kind::FilterProjection => {
                    Arc::new(JitFilterProjectExec::new(input, props, kernels))
                }
                Kind::Aggregate(output) => {
                    Arc::new(JitFusedFilterAggExec::new(input, props, kernels, output))
                }
            });
        }
        let children = plan
            .children()
            .into_iter()
            .map(|child| self.rewrite(Arc::clone(child)))
            .collect::<Result<Vec<_>>>()?;
        replace_children_if_necessary(plan, children)
    }
}

impl PhysicalOptimizerRule for JitFusionRule {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.rewrite(plan)
    }

    fn name(&self) -> &str {
        "tpde_jit_fusion"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

enum Kind {
    Projection,
    FilterProjection,
    Aggregate(AggregateOutput),
}

struct Candidate {
    input: Arc<dyn ExecutionPlan>,
    program: Program,
    kind: Kind,
}

impl Candidate {
    fn fused(&self) -> bool {
        matches!(self.kind, Kind::FilterProjection) || self.program.predicate().is_some()
    }
}

fn match_candidate(plan: &Arc<dyn ExecutionPlan>) -> Option<Candidate> {
    if let Some(aggregate) = plan.downcast_ref::<AggregateExec>() {
        return aggregate_candidate(aggregate);
    }
    if !plan.is::<ProjectionExec>() && !plan.is::<FilterExec>() {
        return None;
    }
    let (input, builder, columns, predicate) = pipeline(plan)?;
    if plan
        .schema()
        .fields()
        .iter()
        .any(|f| physical_type(f.data_type()).is_none())
    {
        return None;
    }
    let columns = columns.into_iter().collect::<Option<Vec<_>>>()?;
    let program = builder.finish(predicate, Sink::Project(columns));
    let kind = if predicate.is_some() {
        Kind::FilterProjection
    } else {
        Kind::Projection
    };
    Some(Candidate {
        input,
        program,
        kind,
    })
}

type Pipeline = (
    Arc<dyn ExecutionPlan>,
    Builder,
    Vec<Option<Value>>,
    Option<Value>,
);

fn pipeline(plan: &Arc<dyn ExecutionPlan>) -> Option<Pipeline> {
    let mut input = plan;
    let mut stages = Vec::new();
    let mut saw_filter = false;
    loop {
        if let Some(project) = input.downcast_ref::<ProjectionExec>() {
            stages.push(input);
            input = project.input();
        } else if let Some(filter) = input.downcast_ref::<FilterExec>()
            && !saw_filter
            && filter.fetch().is_none()
        {
            stages.push(input);
            input = filter.input();
            saw_filter = true;
        } else {
            break;
        }
    }
    let mut builder = Builder::default();
    let mut columns = input_columns(&mut builder, &input.schema());
    let mut predicate = None;
    for stage in stages.into_iter().rev() {
        if let Some(project) = stage.downcast_ref::<ProjectionExec>() {
            columns = project
                .expr()
                .iter()
                .map(|expr| lower(&mut builder, &columns, &expr.expr).map(Some))
                .collect::<Option<Vec<_>>>()?;
        } else if let Some(filter) = stage.downcast_ref::<FilterExec>() {
            let p = lower(&mut builder, &columns, filter.predicate())?;
            if builder.ty(p) != Type::Bool {
                return None;
            }
            predicate = Some(p);
            if let Some(indices) = filter.projection() {
                columns = indices.iter().map(|&i| columns[i]).collect();
            }
        }
    }
    if Arc::ptr_eq(plan, input) && (plan.is::<FilterExec>() || plan.is::<ProjectionExec>()) {
        return None;
    }
    Some((Arc::clone(input), builder, columns, predicate))
}

fn aggregate_candidate(agg: &AggregateExec) -> Option<Candidate> {
    let partial = match agg.mode() {
        AggregateMode::Partial => true,
        AggregateMode::Single | AggregateMode::SinglePartitioned => false,
        _ => return None,
    };
    if agg.group_expr().has_grouping_set()
        || agg.group_expr().num_group_exprs() > 2
        || agg.filter_expr().iter().any(Option::is_some)
        || agg.limit_options().is_some()
        || !agg.dynamic_expressions_produced().is_empty()
        || agg.input().boundedness() != Boundedness::Bounded
        || agg.group_clustering_mode() != &GroupClusteringMode::None
    {
        return None;
    }
    let (input, mut builder, columns, predicate) = pipeline(agg.input())?;
    let keys = agg
        .group_expr()
        .expr()
        .iter()
        .map(|(expr, _)| lower(&mut builder, &columns, expr))
        .collect::<Option<Vec<_>>>()?;
    if keys.iter().any(|&key| builder.ty(key) != Type::I64) {
        return None;
    }
    let schema = agg.schema();
    let mut schema_index = keys.len();
    let mut aggregates = Vec::new();
    let mut output_types = Vec::new();
    for expr in agg.aggr_expr() {
        if expr.is_distinct() || !expr.order_bys().is_empty() {
            return None;
        }
        let udaf = expr.fun();
        let kind = if udaf.inner().is::<Sum>() {
            AggregateKind::Sum
        } else if udaf.inner().is::<Count>() {
            AggregateKind::Count
        } else if udaf.inner().is::<Avg>() {
            AggregateKind::Avg
        } else if udaf.inner().is::<Min>() {
            AggregateKind::Min
        } else if udaf.inner().is::<Max>() {
            AggregateKind::Max
        } else {
            return None;
        };
        let [expr] = expr.expressions().try_into().ok()?;
        let value = lower(&mut builder, &columns, &expr)?;
        let ty = builder.ty(value);
        let expected = match (kind, ty, partial) {
            (AggregateKind::Count, _, _) => &[DataType::Int64][..],
            (AggregateKind::Avg, Type::F64, true) => &[DataType::UInt64, DataType::Float64],
            (AggregateKind::Avg, Type::F64, false) => &[DataType::Float64],
            (AggregateKind::Avg, _, _) => return None,
            (_, Type::F64, _) => &[DataType::Float64],
            (_, Type::I64, _) => &[DataType::Int64],
            _ => return None,
        };
        for dt in expected {
            if schema.fields().get(schema_index)?.data_type() != dt {
                return None;
            }
            schema_index += 1;
        }
        aggregates.push(Aggregate { kind, value });
        output_types.push((kind, ty));
    }
    if schema_index != schema.fields().len() {
        return None;
    }
    let output = AggregateOutput {
        keys: keys.len(),
        aggregates: output_types,
        partial,
    };
    let program = builder.finish(predicate, Sink::Aggregate { keys, aggregates });
    Some(Candidate {
        input,
        program,
        kind: Kind::Aggregate(output),
    })
}

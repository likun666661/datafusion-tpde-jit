use crate::aot_roofline::{self, Aggregate as Work, Groups, State};
use crate::cranelift_ref::CraneliftKernel;
use crate::dataset::{col_f, col_i, partitions, table};
use crate::{Result, median, median_async};
use arrow::array::{Array, ArrayRef, Float64Array, Int64Array, RecordBatch};
use arrow::datatypes::{DataType, SchemaRef};
use datafusion::physical_plan::execution_plan::reset_plan_states;
use datafusion::physical_plan::{ExecutionPlan, collect, displayable};
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_tpde_jit::{JitConfig, jit_session_with_rule};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;
use tpde_aarch64::ir::{
    Aggregate, AggregateKind as A, Binary as B, Builder, Program, Sink, Type, Value,
};
use tpde_aarch64::{CodegenMode, CompiledKernel, Input, InputValues};

pub const Q6: &str = "SELECT SUM(l_extendedprice*l_discount) AS revenue FROM lineitem WHERE l_shipdate>=8766 AND l_shipdate<9131 AND l_discount>=0.05 AND l_discount<=0.07 AND l_quantity<24.0";
pub const Q1: &str = "SELECT l_returnflag,l_linestatus,SUM(l_quantity) AS sum_qty,SUM(l_extendedprice) AS sum_base_price,SUM(l_extendedprice*(1.0-l_discount)) AS sum_disc_price,SUM(l_extendedprice*(1.0-l_discount)*(1.0+l_tax)) AS sum_charge,COUNT(l_quantity) AS count_order FROM lineitem WHERE l_shipdate<=10471 GROUP BY l_returnflag,l_linestatus";
pub const HIGH_CARD: &str = "SELECT l_partkey,SUM(l_extendedprice*(1.0-l_discount)) AS net_rev,COUNT(l_quantity) AS cnt FROM lineitem WHERE l_quantity<40.0 GROUP BY l_partkey";

impl WorkSpec {
    pub fn new(work: Work) -> Self {
        let (name, table, sql, keys, kinds): (_, _, String, _, &[_]) = match work {
            Work::Selectivity(t) => (
                "Selectivity",
                "t",
                format!("SELECT SUM(a*b+c) AS x FROM t WHERE p1>{t:.17} AND p2<0.8"),
                0,
                &[A::Sum][..],
            ),
            Work::Q6 => ("Q6", "lineitem", Q6.into(), 0, &[A::Sum][..]),
            Work::Q1 => (
                "Q1",
                "lineitem",
                Q1.into(),
                2,
                &[A::Sum, A::Sum, A::Sum, A::Sum, A::Count],
            ),
            Work::HighCard => (
                "100K-Group",
                "lineitem",
                HIGH_CARD.into(),
                1,
                &[A::Sum, A::Count],
            ),
            Work::MemBw => (
                "MemBW-Sum",
                "t",
                "SELECT SUM(a) AS x FROM t".into(),
                0,
                &[A::Sum][..],
            ),
            Work::Llc => (
                "LLC-Thrash-1M-Groups",
                "t",
                "SELECT k,SUM(a*b) AS x FROM t GROUP BY k".into(),
                1,
                &[A::Sum][..],
            ),
        };
        Self {
            work,
            name,
            table,
            sql,
            keys,
            kinds,
        }
    }

    pub fn program(&self) -> Program {
        let mut b = Builder::default();
        let (predicate, keys, values) = match self.work {
            Work::Selectivity(threshold) => {
                let p1 = b.input(3, Type::F64);
                let p2 = b.input(4, Type::F64);
                let threshold = constant(&mut b, threshold);
                let limit = constant(&mut b, 0.8);
                let lower = b.binary(B::Gt, p1, threshold);
                let upper = b.binary(B::Lt, p2, limit);
                let pred = b.binary(B::And, lower, upper);
                let a = b.input(0, Type::F64);
                let b0 = b.input(1, Type::F64);
                let c = b.input(2, Type::F64);
                let product = b.binary(B::Mul, a, b0);
                (Some(pred), vec![], vec![b.binary(B::Add, product, c)])
            }
            Work::Q6 => {
                let date = b.input(0, Type::I64);
                let discount = b.input(1, Type::F64);
                let qty = b.input(2, Type::F64);
                let lo = b.constant(Type::I64, Some(8766));
                let hi = b.constant(Type::I64, Some(9131));
                let d1 = constant(&mut b, 0.05);
                let d2 = constant(&mut b, 0.07);
                let q = constant(&mut b, 24.0);
                let predicates = [
                    b.binary(B::Ge, date, lo),
                    b.binary(B::Lt, date, hi),
                    b.binary(B::Ge, discount, d1),
                    b.binary(B::Le, discount, d2),
                    b.binary(B::Lt, qty, q),
                ];
                let predicate = predicates.into_iter().reduce(|x, y| b.binary(B::And, x, y));
                let price = b.input(3, Type::F64);
                (predicate, vec![], vec![b.binary(B::Mul, price, discount)])
            }
            Work::Q1 => {
                let date = b.input(0, Type::I64);
                let cutoff = b.constant(Type::I64, Some(10471));
                let pred = b.binary(B::Le, date, cutoff);
                let discount = b.input(1, Type::F64);
                let qty = b.input(2, Type::F64);
                let price = b.input(3, Type::F64);
                let tax = b.input(4, Type::F64);
                let flag = b.input(5, Type::I64);
                let status = b.input(6, Type::I64);
                let one = constant(&mut b, 1.0);
                let disc_factor = b.binary(B::Sub, one, discount);
                let tax_factor = b.binary(B::Add, one, tax);
                let net = b.binary(B::Mul, price, disc_factor);
                let charge = b.binary(B::Mul, net, tax_factor);
                (
                    Some(pred),
                    vec![flag, status],
                    vec![qty, price, net, charge, qty],
                )
            }
            Work::HighCard => {
                let qty = b.input(2, Type::F64);
                let cap = constant(&mut b, 40.0);
                let pred = b.binary(B::Lt, qty, cap);
                let discount = b.input(1, Type::F64);
                let one = constant(&mut b, 1.0);
                let scale = b.binary(B::Sub, one, discount);
                let price = b.input(3, Type::F64);
                let result = b.binary(B::Mul, price, scale);
                let key = b.input(7, Type::I64);
                (Some(pred), vec![key], vec![result, qty])
            }
            Work::MemBw => (None, vec![], vec![b.input(0, Type::F64)]),
            Work::Llc => {
                let key = b.input(0, Type::I64);
                let a = b.input(1, Type::F64);
                let b0 = b.input(2, Type::F64);
                (None, vec![key], vec![b.binary(B::Mul, a, b0)])
            }
        };
        let aggregates = self
            .kinds
            .iter()
            .copied()
            .zip(values)
            .map(|(kind, value)| Aggregate { kind, value })
            .collect();
        b.finish(predicate, Sink::Aggregate { keys, aggregates })
    }

    fn to_batch(&self, groups: Groups, schema: &SchemaRef) -> Result<RecordBatch> {
        let mut columns: Vec<ArrayRef> = Vec::new();
        let rows: Vec<_> = groups.into_iter().collect();
        for i in 0..self.keys {
            columns.push(Arc::new(Int64Array::from_iter_values(
                rows.iter().map(|(k, _)| k[i]),
            )));
        }
        for (i, a) in self.kinds.iter().enumerate() {
            columns.push(if *a == A::Count {
                Arc::new(Int64Array::from_iter_values(
                    rows.iter().map(|(_, v)| v.count[i] as i64),
                ))
            } else {
                Arc::new(Float64Array::from_iter(
                    rows.iter()
                        .map(|(_, v)| (v.count[i] != 0).then_some(v.sum[i])),
                ))
            });
        }
        Ok(RecordBatch::try_new(schema.clone(), columns)?)
    }
}

fn constant(builder: &mut Builder, value: f64) -> Value {
    builder.constant(Type::F64, Some(value.to_bits()))
}

pub struct WorkSpec {
    pub work: Work,
    pub name: &'static str,
    table: &'static str,
    pub sql: String,
    pub keys: usize,
    kinds: &'static [A],
}

pub struct Prepared {
    ctx: SessionContext,
    plan: Arc<dyn ExecutionPlan>,
    pub compile_us: f64,
}

impl Prepared {
    pub fn schema(&self) -> SchemaRef {
        self.plan.schema()
    }

    pub fn explain(&self) -> String {
        displayable(self.plan.as_ref()).indent(false).to_string()
    }

    pub async fn run(&self) -> Result<Vec<RecordBatch>> {
        let plan = reset_plan_states(Arc::clone(&self.plan))?;
        Ok(collect(plan, self.ctx.task_ctx()).await?)
    }

    pub async fn time(&self) -> Result<f64> {
        median_async(|| self.run()).await
    }
}

pub async fn prepare(
    spec: &WorkSpec,
    batches: &[RecordBatch],
    threads: usize,
    jit: Option<JitConfig>,
) -> Result<Prepared> {
    prepare_sql(&spec.sql, spec.table, batches, threads, jit).await
}

pub async fn prepare_sql(
    sql: &str,
    name: &str,
    batches: &[RecordBatch],
    threads: usize,
    jit: Option<JitConfig>,
) -> Result<Prepared> {
    let config = SessionConfig::new().with_target_partitions(threads);
    let (ctx, rule) = match jit {
        None => (SessionContext::new_with_config(config), None),
        Some(jit) => {
            let (ctx, rule) = jit_session_with_rule(config, jit);
            (ctx, Some(rule))
        }
    };
    ctx.register_table(name, table(batches, threads)?)?;
    let plan = ctx.sql(sql).await?.create_physical_plan().await?;
    let compile_us = rule.map_or(0.0, |r| r.compilation_time().as_secs_f64() * 1e6);
    Ok(Prepared {
        ctx,
        plan,
        compile_us,
    })
}

pub struct PipelineBench {
    pub spec: WorkSpec,
    partitions: Vec<Vec<RecordBatch>>,
    pub program: Program,
}

impl PipelineBench {
    pub fn new(work: Work, batches: &[RecordBatch], threads: usize) -> Self {
        let spec = WorkSpec::new(work);
        let program = spec.program();
        Self {
            spec,
            partitions: partitions(batches, threads),
            program,
        }
    }

    pub fn machine(&self, kernel: &CompiledKernel, schema: &SchemaRef) -> Result<Vec<RecordBatch>> {
        let groups = self.parallel(|batches| {
            let mut table = kernel.aggregate_table()?;
            for batch in batches {
                let inputs = batch
                    .columns()
                    .iter()
                    .map(|col| {
                        let values = if let Some(col) = col.as_any().downcast_ref::<Float64Array>()
                        {
                            InputValues::F64(col.values())
                        } else {
                            let col = col.as_any().downcast_ref::<Int64Array>().unwrap();
                            InputValues::I64(col.values())
                        };
                        Input {
                            values,
                            validity: None,
                        }
                    })
                    .collect::<Vec<_>>();
                kernel.aggregate(&inputs, batch.num_rows(), &mut table)?;
            }
            let mut groups = Groups::new();
            for row in table.rows() {
                let mut key = [0; 2];
                for (i, value) in key.iter_mut().enumerate().take(self.spec.keys) {
                    *value = table.key(row, i).expect("bench keys are non-null");
                }
                let mut state = State::default();
                for (i, a) in self.spec.kinds.iter().enumerate() {
                    let (count, bits) = table.aggregate_state(row, i);
                    state.count[i] = count;
                    if *a != A::Count {
                        state.sum[i] = f64::from_bits(bits);
                    }
                }
                groups.insert(key, state);
            }
            Ok(groups)
        })?;
        Ok(vec![self.spec.to_batch(groups, schema)?])
    }

    pub fn aot(&self, schema: &SchemaRef) -> Result<Vec<RecordBatch>> {
        let groups =
            self.parallel(|batches| Ok(aot_roofline::aggregate(batches, self.spec.work)))?;
        Ok(vec![self.spec.to_batch(groups, schema)?])
    }

    fn parallel(&self, run: impl Fn(&[RecordBatch]) -> Result<Groups> + Sync) -> Result<Groups> {
        if self.partitions.len() == 1 {
            return run(&self.partitions[0]);
        }
        std::thread::scope(|scope| {
            let tasks = self
                .partitions
                .iter()
                .map(|batches| scope.spawn(|| run(batches)))
                .collect::<Vec<_>>();
            let mut combined = Groups::new();
            for task in tasks {
                for (key, value) in task.join().map_err(|_| "benchmark worker panicked")?? {
                    combined.entry(key).or_default().merge(&value);
                }
            }
            Ok(combined)
        })
    }

    pub fn tpde(&self, mode: CodegenMode) -> Result<CompiledKernel> {
        Ok(CompiledKernel::compile(&self.program, mode, false)?)
    }

    pub fn cranelift(&self) -> Result<CraneliftKernel> {
        CraneliftKernel::compile(&self.program, false)
    }

    pub fn assert_parity(
        &self,
        expected: &[RecordBatch],
        actual: &[RecordBatch],
        name: &str,
    ) -> Result<()> {
        let expected = canonical(expected, self.spec.keys)?;
        let actual = canonical(actual, self.spec.keys)?;
        if expected.len() != actual.len() {
            return Err(format!(
                "{name}: group counts differ ({} vs {})",
                expected.len(),
                actual.len()
            )
            .into());
        }
        for (k, exp) in expected {
            let values = actual
                .get(&k)
                .ok_or_else(|| format!("{name}: missing group {k:?}"))?;
            if values.len() != exp.len() {
                return Err(format!("{name}: group {k:?} field counts differ").into());
            }
            for (e, a) in exp.into_iter().zip(values) {
                let equal = match (e, a) {
                    (Cell::Float(e), Cell::Float(a)) => {
                        e.to_bits() == a.to_bits() || (e - a).abs() <= e.abs().max(a.abs()) * 1e-9
                    }
                    (a, b) => a == *b,
                };
                if !equal {
                    return Err(format!("{name}: group {k:?} differs ({e:?}, {a:?})").into());
                }
            }
        }
        Ok(())
    }

    pub fn measure_external(
        &self,
        expected: &[RecordBatch],
        schema: &SchemaRef,
    ) -> Result<Vec<(&'static str, f64, f64)>> {
        let cl = self.cranelift()?;
        self.assert_parity(
            expected,
            &self.machine(cl.kernel(), schema)?,
            "Cranelift-JIT",
        )?;
        self.assert_parity(expected, &self.aot(schema)?, "Rust-AOT (-O3)")?;
        let cl_compile = median(|| self.cranelift())?;
        let cl_exec = median(|| self.machine(cl.kernel(), schema))?;
        let aot_exec = median(|| self.aot(schema))?;
        Ok(vec![
            ("Cranelift-JIT", cl_compile, cl_exec),
            ("Rust-AOT (-O3)", 0.0, aot_exec),
        ])
    }

    pub fn measure_machine(&self, kernel: &CompiledKernel, schema: &SchemaRef) -> Result<f64> {
        median(|| self.machine(kernel, schema))
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Cell {
    Null,
    Int(i64),
    Float(f64),
}

type Canonical = BTreeMap<[i64; 2], Vec<Cell>>;

pub fn canonical(batches: &[RecordBatch], keys: usize) -> Result<Canonical> {
    let mut rows = BTreeMap::new();
    for batch in batches {
        for i in 0..batch.num_rows() {
            let mut key = [0; 2];
            for (k, value) in key.iter_mut().take(keys).enumerate() {
                *value = col_i(batch, k).value(i);
            }
            let mut row = Vec::new();
            for (n, col) in batch.columns().iter().enumerate().skip(keys) {
                row.push(if col.is_null(i) {
                    Cell::Null
                } else if col.data_type() == &DataType::Int64 {
                    Cell::Int(col_i(batch, n).value(i))
                } else {
                    Cell::Float(col_f(batch, n).value(i))
                });
            }
            if rows.insert(key, row).is_some() {
                return Err(format!("duplicate group {key:?}").into());
            }
        }
    }
    Ok(rows)
}

pub async fn cold_sql(
    sql: &str,
    name: &str,
    batches: &[RecordBatch],
    jit: Option<JitConfig>,
) -> Result<(f64, f64)> {
    let mut compilation = Vec::new();
    let config = SessionConfig::new().with_target_partitions(1);
    let data = table(batches, 1)?;
    let mut totals = Vec::new();
    for i in 0..7 {
        let (ctx, rule) = match &jit {
            None => (SessionContext::new_with_config(config.clone()), None),
            Some(jit) => {
                let (ctx, rule) = jit_session_with_rule(config.clone(), jit.clone());
                (ctx, Some(rule))
            }
        };
        ctx.register_table(name, data.clone())?;
        let start = Instant::now();
        let result = ctx.sql(sql).await?.collect().await?;
        std::hint::black_box(result);
        if i >= 2 {
            totals.push(start.elapsed().as_secs_f64() * 1e6);
            compilation.push(rule.map_or(0.0, |r| r.compilation_time().as_secs_f64() * 1e6));
        }
    }
    Ok((crate::middle(compilation), crate::middle(totals)))
}

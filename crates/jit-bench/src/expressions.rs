use crate::aot_roofline::{self, Expression};
use crate::cranelift_ref::CraneliftKernel;
use crate::{Result, median, tpde_name};
use arrow::array::{Array, ArrayRef, Float64Array, RecordBatch};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::common::config::ConfigOptions;
use datafusion::functions::core::nullif;
use datafusion::logical_expr::Operator as O;
use datafusion::physical_expr::expressions::{BinaryExpr, CaseExpr, Column, IsNullExpr, lit};
use datafusion::physical_expr::{PhysicalExpr, ScalarFunctionExpr};
use datafusion_tpde_jit::exec::project_batch;
use datafusion_tpde_jit::lower::lower_projection;
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;
use tpde_aarch64::ir::{Binary, Builder, Program, Sink, Type};
use tpde_aarch64::{CodegenMode, CompiledKernel};

pub type Expr = Arc<dyn PhysicalExpr>;

pub fn bin(a: Expr, op: O, b: Expr) -> Expr {
    Arc::new(BinaryExpr::new(a, op, b))
}

pub fn col(name: &str, i: usize) -> Expr {
    Arc::new(Column::new(name, i))
}

fn expression(work: Expression, schema: &Schema) -> Result<Expr> {
    let (a, b, c, d) = (col("a", 0), col("b", 1), col("c", 2), col("d", 3));
    let mul = |a, b| bin(a, O::Multiply, b);
    let add = |a, b| bin(a, O::Plus, b);
    let sub = |a, b| bin(a, O::Minus, b);
    Ok(match work {
        Expression::Breakeven => add(
            mul(sub(add(mul(a.clone(), b.clone()), c.clone()), d), lit(0.5)),
            mul(sub(a, c), add(b, lit(1.5))),
        ),
        Expression::Depth(depth) => (0..depth).fold(a, |x, i| {
            if i % 2 == 0 {
                mul(x, b.clone())
            } else {
                add(x, c.clone())
            }
        }),
        Expression::Spill48 => (0..48)
            .map(|i| add(a.clone(), lit(i as f64 * 0.125)))
            .reduce(add)
            .unwrap(),
        Expression::Dirty => {
            let flags = bin(
                bin(col("flag_a", 4), O::Gt, lit(0i64)),
                O::And,
                bin(col("flag_b", 5), O::Lt, lit(50i64)),
            );
            let test = bin(flags, O::Or, Arc::new(IsNullExpr::new(col("flag_c", 6))));
            let denom = Arc::new(ScalarFunctionExpr::try_new(
                nullif(),
                vec![d, lit(0.0)],
                schema,
                Arc::new(ConfigOptions::new()),
            )?);
            let yes = bin(add(mul(a.clone(), b.clone()), c), O::Divide, denom);
            let no = mul(sub(a, b), lit(0.25));
            Arc::new(CaseExpr::try_new(None, vec![(test, yes)], Some(no))?)
        }
    })
}

fn spill_program() -> Program {
    let mut ir = Builder::default();
    let a = ir.input(0, Type::F64);
    let live = (0..48)
        .map(|i| {
            let constant = ir.constant(Type::F64, Some((i as f64 * 0.125).to_bits()));
            ir.binary(Binary::Add, a, constant)
        })
        .collect::<Vec<_>>();
    let result = live
        .into_iter()
        .reduce(|x, y| ir.binary(Binary::Add, x, y))
        .unwrap();
    ir.finish(None, Sink::Project(vec![result]))
}

pub struct ExprBench {
    work: Expression,
    batches: Vec<RecordBatch>,
    native: Expr,
    program: Program,
    schema: SchemaRef,
    nullable: bool,
}

#[derive(Clone, Copy, Default)]
pub struct Timing {
    pub compile_us: f64,
    pub exec_us: f64,
    pub cold_us: f64,
    pub code_bytes: usize,
    pub spills: usize,
    pub ops: usize,
}

impl ExprBench {
    pub fn new(work: Expression, batch: &RecordBatch, total: usize) -> Result<Self> {
        let nullable = batch.columns().iter().any(|c| c.null_count() != 0);
        let native = expression(work, &batch.schema())?;
        let program = if matches!(work, Expression::Spill48) {
            spill_program()
        } else {
            lower_projection(std::slice::from_ref(&native), &batch.schema())
                .ok_or("expression did not lower")?
        };
        let size = batch.num_rows();
        let batches = (0..total)
            .step_by(size)
            .map(|i| batch.slice(0, size.min(total - i)))
            .collect();
        let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Float64, true)]));
        Ok(Self {
            work,
            batches,
            native,
            program,
            schema,
            nullable,
        })
    }

    fn native(&self, batch: &RecordBatch) -> Result<ArrayRef> {
        Ok(self.native.evaluate(batch)?.into_array(batch.num_rows())?)
    }

    fn compiled(&self, kernel: &CompiledKernel, batch: &RecordBatch) -> Result<ArrayRef> {
        Ok(project_batch(kernel, batch, self.schema.clone())?
            .column(0)
            .clone())
    }

    fn aot(&self, batch: &RecordBatch) -> Result<ArrayRef> {
        Ok(Arc::new(aot_roofline::project(batch, self.work)))
    }

    fn all(&self, mut execute: impl FnMut(&RecordBatch) -> Result<ArrayRef>) -> Result<()> {
        for batch in &self.batches {
            black_box(execute(batch)?);
        }
        Ok(())
    }

    pub fn measure(
        &self,
        modes: &[CodegenMode],
        cold: bool,
    ) -> Result<Vec<(&'static str, Timing)>> {
        let cl = CraneliftKernel::compile(&self.program, self.nullable)?;
        let tpde = modes
            .iter()
            .map(|&mode| CompiledKernel::compile(&self.program, mode, self.nullable))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let mut checked = 0;
        for batch in &self.batches {
            // Suite 2 repeats the same batch. Verify each distinct length (including the tail).
            if batch.num_rows() == checked {
                continue;
            }
            checked = batch.num_rows();
            let reference = self.native(batch)?;
            for (name, kernel) in modes
                .iter()
                .map(|&m| tpde_name(m))
                .zip(&tpde)
                .chain(std::iter::once(("Cranelift-JIT", cl.kernel())))
            {
                assert_float(&reference, &self.compiled(kernel, batch)?, name)?;
            }
            assert_float(&reference, &self.aot(batch)?, "Rust-AOT (-O3)")?;
        }
        let mut times = Vec::new();
        let datafusion = median(|| self.all(|batch| self.native(batch)))?;
        times.push((
            "DataFusion-Native",
            Timing {
                exec_us: datafusion,
                cold_us: datafusion,
                ops: self.program.expression_ops(),
                ..Timing::default()
            },
        ));
        for (&mode, kernel) in modes.iter().zip(&tpde) {
            let exec_us = median(|| self.all(|batch| self.compiled(kernel, batch)))?;
            let (compile_us, cold_us) = self.compile_times(
                cold,
                || Ok(CompiledKernel::compile(&self.program, mode, self.nullable)?),
                |k| k,
            )?;
            let stats = kernel.stats();
            if matches!(self.work, Expression::Spill48) && stats.spill_slots == 0 {
                return Err("Spill48 did not spill".into());
            }
            times.push((
                tpde_name(mode),
                Timing {
                    compile_us,
                    exec_us,
                    cold_us,
                    code_bytes: stats.code_bytes,
                    spills: stats.spill_slots,
                    ops: stats.ir_ops,
                },
            ));
        }
        let exec_us = median(|| self.all(|batch| self.compiled(cl.kernel(), batch)))?;
        let (compile_us, cold_us) = self.compile_times(
            cold,
            || CraneliftKernel::compile(&self.program, self.nullable),
            CraneliftKernel::kernel,
        )?;
        times.push((
            "Cranelift-JIT",
            Timing {
                compile_us,
                exec_us,
                cold_us,
                code_bytes: cl.kernel().stats().code_bytes,
                ops: self.program.expression_ops(),
                ..Timing::default()
            },
        ));
        let aot = median(|| self.all(|batch| self.aot(batch)))?;
        times.push((
            "Rust-AOT (-O3)",
            Timing {
                exec_us: aot,
                cold_us: aot,
                ops: self.program.expression_ops(),
                ..Timing::default()
            },
        ));
        Ok(times)
    }

    fn compile_times<T>(
        &self,
        cold: bool,
        mut compile: impl FnMut() -> Result<T>,
        kernel: impl Fn(&T) -> &CompiledKernel,
    ) -> Result<(f64, f64)> {
        let mut samples = Vec::new();
        let total = median(|| {
            let start = Instant::now();
            let compiled = compile()?;
            samples.push(start.elapsed().as_secs_f64() * 1e6);
            if cold {
                self.all(|batch| self.compiled(kernel(&compiled), batch))?;
            }
            Ok(())
        })?;
        // The compile/execute split is measured inside each cold trial. The first two
        // observations are warmups and are excluded from both medians.
        let mut compile = samples.split_off(2);
        compile.sort_by(f64::total_cmp);
        Ok((compile[compile.len() / 2], if cold { total } else { 0.0 }))
    }
}

pub fn assert_float(expected: &ArrayRef, actual: &ArrayRef, contender: &str) -> Result<()> {
    let expected = expected
        .as_any()
        .downcast_ref::<Float64Array>()
        .ok_or("expected Float64 output")?;
    let actual = actual
        .as_any()
        .downcast_ref::<Float64Array>()
        .ok_or("expected Float64 output")?;
    if expected.len() != actual.len() {
        return Err(format!("{contender}: different output length").into());
    }
    for (i, (e, a)) in expected.iter().zip(actual.iter()).enumerate() {
        let equal = match (e, a) {
            (Some(e), Some(a)) => e.to_bits() == a.to_bits() || (e.is_nan() && a.is_nan()),
            (None, None) => true,
            _ => false,
        };
        if !equal {
            return Err(format!("{contender}: row {i} differs ({e:?}, {a:?})").into());
        }
    }
    Ok(())
}

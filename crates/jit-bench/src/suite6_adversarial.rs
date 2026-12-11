use crate::aot_roofline::{Aggregate, Expression};
use crate::dataset::{ROWS, batch, batches, floats, random, unit};
use crate::expressions::{ExprBench, assert_float};
use crate::pipelines::{PipelineBench, cold_sql, prepare, prepare_sql};
use crate::{Result, csv};
use arrow::datatypes::DataType::{Float64 as F, Int64 as I};
use datafusion_tpde_jit::JitConfig;
use std::fs::File;
use std::io::Write;

const FORCE: &str = "TPDE-JIT (Force-On)";
const GUARDED: &str = "TPDE-JIT (Cost-Guarded)";
const NATIVE: &str = "DataFusion-Native";

pub async fn run() -> Result<()> {
    let mut file = csv(
        "suite6_adversarial",
        "workload,contender,compile_us,exec_ms,total_ms,speedup_vs_df,verified,used_jit",
    )?;
    {
        let data = batches(ROWS, |start, n| {
            batch(start, n, &[("a", F)], |r, _| unit(r, 1).to_bits())
        });
        aggregate_case(&mut file, Aggregate::MemBw, &data).await?;
    }
    tiny(&mut file).await?;
    {
        let data = batches(ROWS, |start, n| {
            batch(start, n, &[("k", I), ("a", F), ("b", F)], |r, i| {
                if i == 0 {
                    random(r, 1) % 1_000_000
                } else {
                    unit(r, i as u64 + 1).to_bits()
                }
            })
        });
        aggregate_case(&mut file, Aggregate::Llc, &data).await?;
    }
    Ok(())
}

fn config(force: bool) -> JitConfig {
    JitConfig {
        force_jit: force,
        ..Default::default()
    }
}

async fn aggregate_case(
    file: &mut File,
    work: Aggregate,
    data: &[arrow::array::RecordBatch],
) -> Result<()> {
    let bench = PipelineBench::new(work, data, 1);
    let native = prepare(&bench.spec, data, 1, None).await?;
    let forced = prepare(&bench.spec, data, 1, Some(config(true))).await?;
    let guarded = prepare(&bench.spec, data, 1, Some(config(false))).await?;
    let expected = native.run().await?;
    let schema = native.schema();
    let forced_plan = forced.explain();
    let guarded_plan = guarded.explain();
    if !forced_plan.contains("JitFusedFilterAggExec")
        || (matches!(work, Aggregate::MemBw) && !forced_plan.contains("mode=NeonSimd"))
        || guarded_plan.contains("JitFusedFilterAggExec")
    {
        return Err(format!(
            "unexpected adversarial plan for {}:\n{forced_plan}\n{guarded_plan}",
            bench.spec.name
        )
        .into());
    }
    bench.assert_parity(&expected, &forced.run().await?, FORCE)?;
    bench.assert_parity(&expected, &guarded.run().await?, GUARDED)?;
    let external = bench.measure_external(&expected, &schema)?;
    let baseline = native.time().await?;
    let mut data = vec![
        (NATIVE, 0.0, baseline, baseline, false),
        (FORCE, forced.compile_us, forced.time().await?, 0.0, true),
        (
            GUARDED,
            guarded.compile_us,
            guarded.time().await?,
            0.0,
            false,
        ),
    ];
    data.extend(
        external
            .into_iter()
            .map(|(name, compile, exec)| (name, compile, exec, 0.0, name == "Cranelift-JIT")),
    );
    for (name, compile, exec, _, used_jit) in data {
        record(
            file,
            bench.spec.name,
            name,
            compile,
            exec,
            exec,
            baseline,
            used_jit,
        )?;
    }
    file.flush()?;
    Ok(())
}

async fn tiny(file: &mut File) -> Result<()> {
    let batch = floats(500);
    let data = std::slice::from_ref(&batch);
    let sql = "SELECT ((((a*b+c)*b+c)*b+c)*b+c) AS x FROM t";
    let native = prepare_sql(sql, "t", data, 1, None).await?;
    let expected = native.run().await?;
    let mut other = Vec::new();
    for (name, force) in [(FORCE, true), (GUARDED, false)] {
        let plan = prepare_sql(sql, "t", data, 1, Some(config(force))).await?;
        let explain = plan.explain();
        if explain.contains("JitProjectionExec") != force {
            return Err(format!("unexpected Tiny-500-Cold plan:\n{explain}").into());
        }
        let actual = plan.run().await?;
        assert_float(expected[0].column(0), actual[0].column(0), name)?;
        let exec = plan.time().await?;
        let (compile, total) = cold_sql(sql, "t", data, Some(config(force))).await?;
        other.push((name, compile, exec, total, force));
    }
    let (_, native_cold) = cold_sql(sql, "t", data, None).await?;
    let native_exec = native.time().await?;
    record(
        file,
        "Tiny-500-Cold",
        NATIVE,
        0.0,
        native_exec,
        native_cold,
        native_cold,
        false,
    )?;
    let contenders = ExprBench::new(Expression::Depth(8), &batch, 500)?.measure(&[], true)?;
    for (name, timing) in contenders.into_iter().filter(|(name, _)| *name != NATIVE) {
        other.push((
            name,
            timing.compile_us,
            timing.exec_us,
            timing.cold_us,
            name == "Cranelift-JIT",
        ));
    }
    for (name, compile, exec, total, used_jit) in other {
        record(
            file,
            "Tiny-500-Cold",
            name,
            compile,
            exec,
            total,
            native_cold,
            used_jit,
        )?;
    }
    file.flush()?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn record(
    file: &mut File,
    work: &str,
    name: &str,
    compile: f64,
    exec: f64,
    total: f64,
    baseline: f64,
    used_jit: bool,
) -> Result<()> {
    writeln!(
        file,
        "{work},{name},{compile:.3},{:.3},{:.3},{:.6},true,{used_jit}",
        exec / 1000.0,
        total / 1000.0,
        baseline / total
    )?;
    Ok(())
}

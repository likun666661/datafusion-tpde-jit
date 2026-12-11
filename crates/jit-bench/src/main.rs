mod aot_roofline;
mod cranelift_ref;
mod dataset;
mod expressions;
mod pipelines;
mod suite1_breakeven;
mod suite2_depth_spill;
mod suite3_selectivity;
mod suite4_null_torture;
mod suite5_pipeline_tpch;
mod suite6_adversarial;

use std::fs::{self, File};
use std::future::Future;
use std::hint::black_box;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;
use tpde_aarch64::CodegenMode;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

const USAGE: &str = "Usage: jit-bench --suite all|1|2|3|4|5|6 [--export-tpch <path>]";

fn csv(name: &str, header: &str) -> Result<File> {
    fs::create_dir_all("docs")?;
    let mut file = File::create(format!("docs/{name}.csv"))?;
    writeln!(file, "{header}")?;
    Ok(file)
}

fn middle(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

fn median<T>(mut run: impl FnMut() -> Result<T>) -> Result<f64> {
    let mut samples = Vec::with_capacity(5);
    for i in 0..7 {
        let start = Instant::now();
        let output = black_box(run()?);
        if i >= 2 {
            samples.push(start.elapsed().as_secs_f64() * 1e6);
        }
        drop(output);
    }
    Ok(middle(samples))
}

async fn median_async<T, F: Future<Output = Result<T>>>(mut run: impl FnMut() -> F) -> Result<f64> {
    let mut samples = Vec::with_capacity(5);
    for i in 0..7 {
        let start = Instant::now();
        let output = black_box(run().await?);
        if i >= 2 {
            samples.push(start.elapsed().as_secs_f64() * 1e6);
        }
        drop(output);
    }
    Ok(middle(samples))
}

fn tpde_name(mode: CodegenMode) -> &'static str {
    match mode {
        CodegenMode::Branchy => "TPDE-JIT (Branchy)",
        CodegenMode::Branchless => "TPDE-JIT (Branchless CSEL)",
        CodegenMode::NeonSimd => "TPDE-JIT (NeonSimd)",
    }
}

#[tokio::main(flavor = "multi_thread", worker_threads = 8)]
async fn main() -> Result<()> {
    let mut suite = None;
    let mut export = None;
    let mut args = std::env::args_os().skip(1);
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("-h" | "--help") => {
                println!("{USAGE}");
                return Ok(());
            }
            Some("--suite") if suite.is_none() => {
                let val = args.next().ok_or(USAGE)?;
                suite = Some(match val.to_str() {
                    Some("all") => 0,
                    Some(n @ ("1" | "2" | "3" | "4" | "5" | "6")) => n.parse::<usize>()?,
                    _ => return Err(USAGE.into()),
                });
            }
            Some("--export-tpch") if export.is_none() => {
                export = Some(PathBuf::from(args.next().ok_or(USAGE)?))
            }
            _ => return Err(USAGE.into()),
        }
    }
    let suite = suite.ok_or(USAGE)?;
    if export.is_some() && suite != 0 && suite != 5 {
        return Err("--export-tpch requires --suite 5 or all".into());
    }
    if cfg!(debug_assertions) {
        return Err("run the benchmark with cargo run --release".into());
    }
    for n in 1..=6 {
        if suite != 0 && n != suite {
            continue;
        }
        eprintln!("Running suite {n}");
        match n {
            1 => suite1_breakeven::run()?,
            2 => suite2_depth_spill::run()?,
            3 => suite3_selectivity::run().await?,
            4 => suite4_null_torture::run()?,
            5 => suite5_pipeline_tpch::run(export.as_deref()).await?,
            6 => suite6_adversarial::run().await?,
            _ => unreachable!(),
        }
    }
    Ok(())
}

#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
mod tests {
    use super::*;
    use crate::aot_roofline::{Aggregate, Expression};
    use crate::dataset::{batches, dirty, floats, lineitem};
    use crate::expressions::ExprBench;
    use crate::pipelines::{PipelineBench, prepare};

    #[test]
    fn projection_contenders_smoke() -> Result<()> {
        for (work, batch) in [
            (Expression::Breakeven, floats(1001)),
            (Expression::Depth(8), floats(513)),
            (Expression::Spill48, floats(517)),
            (Expression::Dirty, dirty(501, 25, 13)),
            (Expression::Dirty, dirty(503, 0, 7)),
        ] {
            let times = ExprBench::new(work, &batch, batch.num_rows())?
                .measure(&[CodegenMode::Branchless, CodegenMode::NeonSimd], false)?;
            assert_eq!(times.len(), 5);
        }
        Ok(())
    }

    #[tokio::test]
    async fn pipeline_contenders_smoke() -> Result<()> {
        let data = batches(17_111, lineitem);
        for threads in [1, 8] {
            for work in [Aggregate::Q6, Aggregate::Q1, Aggregate::HighCard] {
                let bench = PipelineBench::new(work, &data, threads);
                let native = prepare(&bench.spec, &data, threads, None).await?;
                let expected = native.run().await?;
                let schema = native.schema();
                bench.assert_parity(&expected, &native.run().await?, "re-executed DataFusion")?;
                let cranelift = bench.cranelift()?;
                bench.assert_parity(
                    &expected,
                    &bench.machine(cranelift.kernel(), &schema)?,
                    "Cranelift-JIT",
                )?;
                bench.assert_parity(&expected, &bench.aot(&schema)?, "Rust-AOT (-O3)")?;
            }
        }
        Ok(())
    }
}

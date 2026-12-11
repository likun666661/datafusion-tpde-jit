use crate::aot_roofline::Aggregate;
use crate::dataset::{ROWS, batches, export, lineitem};
use crate::pipelines::{Cell, PipelineBench, canonical, prepare};
use crate::{Result, csv};
use datafusion_tpde_jit::JitConfig;
use std::io::Write;
use std::path::Path;
use tpde_aarch64::CodegenMode::{Branchless, NeonSimd};

pub async fn run(export_path: Option<&Path>) -> Result<()> {
    let data = batches(ROWS, lineitem);
    if let Some(path) = export_path {
        export(path, &data)?;
    }
    let mut file = csv(
        "suite5_pipeline_tpch",
        "query,threads,contender,compile_us,exec_ms,speedup_vs_df,verified",
    )?;
    let mut reference = if export_path.is_some() {
        Some(csv(
            "suite5_reference",
            "query,threads,kind,key0,key1,values",
        )?)
    } else {
        None
    };
    for work in [Aggregate::Q6, Aggregate::Q1, Aggregate::HighCard] {
        for threads in [1, 8] {
            let bench = PipelineBench::new(work, &data, threads);
            let native = prepare(&bench.spec, &data, threads, None).await?;
            let expected = native.run().await?;
            let schema = native.schema();
            let mut plans = Vec::new();
            for (name, mode) in [
                ("DataFusion+TPDE-JIT (Branchless)", Branchless),
                ("DataFusion+TPDE-JIT (NeonSimd)", NeonSimd),
            ] {
                let jit = prepare(
                    &bench.spec,
                    &data,
                    threads,
                    Some(JitConfig {
                        mode,
                        force_jit: true,
                        ..Default::default()
                    }),
                )
                .await?;
                let plan = jit.explain();
                if !plan.contains("JitFusedFilterAggExec")
                    || (threads == 8 && bench.spec.keys != 0 && !plan.contains("FinalPartitioned"))
                {
                    return Err(
                        format!("{} {threads}T failed to fuse:\n{plan}", bench.spec.name).into(),
                    );
                }
                bench.assert_parity(&expected, &jit.run().await?, name)?;
                plans.push((name, jit));
            }
            let external = bench.measure_external(&expected, &schema)?;
            if let Some(reference) = &mut reference {
                for (keys, values) in canonical(&expected, bench.spec.keys)? {
                    let types: String = values
                        .iter()
                        .map(|c| match c {
                            Cell::Int(_) => 'i',
                            Cell::Float(_) => 'f',
                            Cell::Null => 'n',
                        })
                        .collect();
                    let values = values
                        .iter()
                        .map(|v| match v {
                            Cell::Int(i) => i.to_string(),
                            Cell::Float(f) => f.to_string(),
                            Cell::Null => String::new(),
                        })
                        .collect::<Vec<_>>()
                        .join("|");
                    writeln!(
                        reference,
                        "{},{threads},{types},{},{},{values}",
                        bench.spec.name, keys[0], keys[1]
                    )?;
                }
            }
            let baseline = native.time().await?;
            let mut results = vec![("DataFusion-Native", 0.0, baseline)];
            for (name, jit) in plans {
                results.push((name, jit.compile_us, jit.time().await?));
            }
            results.extend(external);
            for (name, compile, time) in results {
                writeln!(
                    file,
                    "{},{threads},{name},{compile:.3},{:.3},{:.6},true",
                    bench.spec.name,
                    time / 1000.0,
                    baseline / time
                )?;
            }
            file.flush()?;
        }
    }
    Ok(())
}

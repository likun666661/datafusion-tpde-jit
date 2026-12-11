use crate::aot_roofline::Aggregate;
use crate::dataset::{ROWS, batch, batches, unit};
use crate::pipelines::{PipelineBench, prepare};
use crate::{Result, csv, tpde_name};
use arrow::datatypes::DataType;
use std::io::Write;
use tpde_aarch64::CodegenMode::{Branchless, Branchy, NeonSimd};

pub async fn run() -> Result<()> {
    let mut file = csv(
        "suite3_selectivity",
        "selectivity_pct,contender,exec_ms,throughput_mrows_s,speedup_vs_df",
    )?;
    let columns = ["a", "b", "c", "p1", "p2"].map(|name| (name, DataType::Float64));
    let data = batches(ROWS, |start, n| {
        batch(start, n, &columns, |r, i| unit(r, i as u64 + 1).to_bits())
    });
    for selectivity in [0.1, 1., 5., 10., 25., 50., 75., 90., 99.] {
        // Adjust both independent cutoffs once the 0.8 marginal is insufficient.
        let p2_cutoff = (selectivity / 100.0f64).max(0.8);
        let threshold = 1.0 - selectivity / (100.0 * p2_cutoff);
        let data = if p2_cutoff == 0.8 {
            data.clone()
        } else {
            // Rescale the independently uniform column so P(p2 < .8) is p2_cutoff.
            batches(ROWS, |start, n| {
                batch(start, n, &columns, |r, i| {
                    let x = unit(r, i as u64 + 1);
                    (if i == 4 { x * (0.8 / p2_cutoff) } else { x }).to_bits()
                })
            })
        };
        let bench = PipelineBench::new(Aggregate::Selectivity(threshold), &data, 1);
        let baseline = prepare(&bench.spec, &data, 1, None).await?;
        let schema = baseline.schema();
        let expected = baseline.run().await?;
        let modes = [Branchy, Branchless, NeonSimd];
        let kernels = modes
            .map(|m| bench.tpde(m))
            .into_iter()
            .collect::<Result<Vec<_>>>()?;
        for (mode, kernel) in modes.into_iter().zip(&kernels) {
            bench.assert_parity(&expected, &bench.machine(kernel, &schema)?, tpde_name(mode))?;
        }
        let external = bench.measure_external(&expected, &schema)?;
        let native = baseline.time().await?;
        let mut results = vec![("DataFusion-Native", native)];
        for (mode, kernel) in modes.into_iter().zip(&kernels) {
            results.push((tpde_name(mode), bench.measure_machine(kernel, &schema)?));
        }
        results.extend(external.into_iter().map(|(n, _, t)| (n, t)));
        for (name, time) in results {
            writeln!(
                file,
                "{selectivity},{name},{:.3},{:.3},{:.6}",
                time / 1000.0,
                ROWS as f64 / time,
                native / time
            )?;
        }
        file.flush()?;
    }
    Ok(())
}

use crate::aot_roofline::Expression;
use crate::dataset::floats;
use crate::expressions::ExprBench;
use crate::{Result, csv};
use std::io::Write;
use tpde_aarch64::CodegenMode::{Branchless, NeonSimd};

pub fn run() -> Result<()> {
    let mut file = csv(
        "suite2_depth_spill",
        "batch_size,depth_label,expr_ops,contender,compile_us,exec_ms,throughput_mrows_s,spill_slots,speedup_vs_df",
    )?;
    let rows = 4_000_000;
    for size in [8192, 65536] {
        let batch = floats(size);
        for depth in [1, 2, 4, 8, 16, 32, 48] {
            let (work, label) = if depth == 48 {
                (Expression::Spill48, "Spill48".into())
            } else {
                (Expression::Depth(depth), depth.to_string())
            };
            let times =
                ExprBench::new(work, &batch, rows)?.measure(&[Branchless, NeonSimd], false)?;
            let baseline = times[0].1.exec_us;
            for (name, t) in times {
                writeln!(
                    file,
                    "{size},{label},{},{name},{:.3},{:.3},{:.3},{},{:.6}",
                    t.ops,
                    t.compile_us,
                    t.exec_us / 1000.0,
                    rows as f64 / t.exec_us,
                    t.spills,
                    baseline / t.exec_us
                )?;
            }
            file.flush()?;
        }
    }
    Ok(())
}

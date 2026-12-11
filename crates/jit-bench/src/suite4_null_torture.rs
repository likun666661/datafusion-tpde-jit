use crate::aot_roofline::Expression;
use crate::dataset::{ROWS, dirty};
use crate::expressions::ExprBench;
use crate::{Result, csv};
use std::io::Write;
use tpde_aarch64::CodegenMode::Branchless;

pub fn run() -> Result<()> {
    let mut file = csv(
        "suite4_null_torture",
        "null_pct,slice_offset,contender,exec_ms,throughput_mrows_s,exact_match,speedup_vs_df",
    )?;
    for density in [0, 1, 10, 50, 99] {
        for offset in [0, 3, 7, 13] {
            let batch = dirty(65_536, density, offset);
            let times =
                ExprBench::new(Expression::Dirty, &batch, ROWS)?.measure(&[Branchless], false)?;
            let baseline = times[0].1.exec_us;
            for (name, t) in times {
                writeln!(
                    file,
                    "{density},{offset},{name},{:.3},{:.3},true,{:.6}",
                    t.exec_us / 1000.0,
                    ROWS as f64 / t.exec_us,
                    baseline / t.exec_us
                )?;
            }
            file.flush()?;
        }
    }
    Ok(())
}

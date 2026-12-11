use crate::aot_roofline::Expression;
use crate::dataset::floats;
use crate::expressions::ExprBench;
use crate::{Result, csv};
use std::io::Write;
use tpde_aarch64::CodegenMode::{Branchless, NeonSimd};

pub fn run() -> Result<()> {
    let mut file = csv(
        "suite1_breakeven",
        "rows,contender,compile_us,exec_us,cold_total_us,warm_total_us,ir_ops,code_bytes,speedup_cold_vs_df,speedup_warm_vs_df",
    )?;
    for rows in [1_000, 10_000, 100_000, 1_000_000, 10_000_000] {
        let times = ExprBench::new(Expression::Breakeven, &floats(rows), rows)?
            .measure(&[Branchless, NeonSimd], true)?;
        let baseline = times[0].1.exec_us;
        for (name, t) in times {
            writeln!(
                file,
                "{rows},{name},{:.3},{:.3},{:.3},{:.3},{},{},{:.6},{:.6}",
                t.compile_us,
                t.exec_us,
                t.cold_us,
                t.exec_us,
                t.ops,
                t.code_bytes,
                baseline / t.cold_us,
                baseline / t.exec_us
            )?;
        }
        file.flush()?;
    }
    Ok(())
}

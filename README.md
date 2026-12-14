# `datafusion-tpde-jit`

Pure-Rust **PLDI'25 TPDE-style single-pass SSA → AArch64 (`MAP_JIT`) JIT compiler** integrated directly into **Apache DataFusion 56.0** as a cost-based `PhysicalOptimizerRule` (`JitFusionRule`) — zero LLVM, zero C++, sub-50 µs compilation latency on Apple Silicon.

## Highlights (Apple M5 ARM64, 100% Parity Verified vs DataFusion 56.0 & DuckDB 2.0.1)

- **Sub-10 µs Single-Pass Compilation**: Compiles fused expression trees to native AArch64 NEON machine code in **`7.2–9.7 µs`** (**14× faster compile time than Cranelift-JIT**), breaking even *including cold compile time* at just **10,000 rows (`2.01×` faster than DataFusion Native)** and hitting **`4.08×`** at 10M rows.
- **6-for-6 Clean Sweep on End-to-End Real DataFusion 56.0 SQL (10M-Row TPC-H)**:
  - **TPC-H Q6**: **`8.92 ms` (`1T`, `1.78×` vs DataFusion, `1.89×` faster than DuckDB 2.0.1)** and **`3.30 ms` (`8T`, `3.03B rows/s`, `1.47×` vs DataFusion, `1.33×` faster than DuckDB 2.0.1)**.
  - **TPC-H Q1**: **`20.66 ms` (`1T`, `5.64×` vs DataFusion, `3.12×` faster than DuckDB 2.0.1, `1.38×` faster than Rust AOT `-O3`)** and **`6.39 ms` (`8T`, `4.07×` vs DataFusion, `2.09×` faster than DuckDB 2.0.1)**.
  - **100K-Group HashAgg**: **`33.80 ms` (`1T`, `1.72×` vs DataFusion, `2.64×` faster than DuckDB 2.0.1)** and **`15.85 ms` (`8T`, `1.97×` vs DataFusion, `2.73×` faster than DuckDB 2.0.1)**.
- **Beats Arrow SIMD Even on Pure Memory-Bandwidth `SUM(a)`**: 4× unrolled multi-accumulator NEON reaches **`1.396 ms` (`57.3 GB/s`, `1.16×` vs DataFusion/Arrow SIMD `1.615 ms`)** on 10M rows!
- **Flattens the 50% Selectivity Branch-Misprediction Cliff at `1.50B rows/s`**: `NeonSimd` runs at a flat **`6.57–6.90 ms`** across `0.1%..99%` random selectivity — **`7.44×` faster than Cranelift**, **`6.82×` faster than Branchy**, and **`3.25×–4.74×` faster than DataFusion Native**.
- **Up to `6.48×` Speedup on Deep Expressions + Automatic Stack Spilling**: Tracks within 10% of LLVM `-O3` AOT across `D=1..16` (`1.01×` at `D=1` 64K batch up to `6.48×` at `D=16`) and handles `Spill48` (`20` Belady stack spill slots, `18.6 µs` compile) at **`3.23×`**.
- **100% Dirty-SQL & Arrow Fidelity**: Verified via 2,048-case randomized `proptest` fuzzing + 20-cell NULL/slice-offset matrix (`0%–99%` NULLs, unaligned offsets `3, 7, 13`, SQL 3-valued logic, `CASE WHEN`, `NULLIF` div-by-zero, `-0.0`, `+NaN`, `-NaN`).
- **Multi-Table Optimization & SIGMOD'23 Free Join WCOJ (`crates/datafusion-freejoin-cbo`)**:
  - **Cyclic Join Slaughterhouse (`8T`)**: `FreeJoin-COLT` hits **`3.58 ms` on 6-way `4-Clique` (`153.5×` faster than DataFusion 56.0's `549 ms` and `84.4×` faster than DuckDB 2.0.1's `302 ms`, `0` intermediate rows vs `24.9M`)**, **`1.92 ms` on `Triangle` (`252.6×` vs DataFusion)**, **`3.56 ms` on `Bowtie` (`143.0×` vs DataFusion, beats DuckDB)**, and **`2.91 ms` on `4-Cycle` (`30.5×` vs DataFusion, beats DuckDB)**!
  - **Hybrid Cyclic + Star (`8T`)**: **`3.86 ms`** (**`127.0×` faster than DataFusion 56.0**, **`6.05×` faster than DuckDB 2.0.1**, **`2.18×` faster than Textbook Eager WCOJ**).
  - **SIGMOD'06 DPccp CBO (`8T` 5-Table Star/Snowflake)**: **`2.37 ms`** (**`1.66×` faster than DataFusion 56.0**, **`7.03×` faster than 100× misestimated stats**, and **beats DuckDB 2.0.1's `2.74 ms`**); automatic cost guard prevents WCOJ regression on plain acyclic 2-table joins (`1.04×`).

## Quick Start

```bash
# Run all unit tests + 256-case randomized proptest fuzzer
cargo test --workspace

# Run extended 2,048-case fuzzer & clippy
PROPTEST_CASES=2048 cargo test -p datafusion-tpde-jit --test fuzz
cargo clippy --workspace --all-targets -- -D warnings

# Run all 6 release benchmark suites + DuckDB 2.0.1 comparison + plots
RUSTFLAGS="-C target-cpu=native" cargo run --release -p jit-bench -- --suite all --export-tpch /tmp/tpch_10m.parquet
uv run --with 'duckdb==2.0.1' python3 scripts/run_duckdb_tpch.py /tmp/tpch_10m.parquet
uv run --with matplotlib --with numpy python3 scripts/plot_figures.py
```

See [docs/deep-dive-report.md](docs/deep-dive-report.md) (TPDE-JIT Suites 1–6), [docs/freejoin-cbo-report.md](docs/freejoin-cbo-report.md) (Free Join WCOJ + DPccp CBO Suites J1–J4), and [SPEC-PERF-PASS.md](SPEC-PERF-PASS.md) for full analysis and 300-DPI figures.

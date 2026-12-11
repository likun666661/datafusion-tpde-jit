# `datafusion-tpde-jit` Specification

## 1. Mission & Architecture Overview

Build a standalone, publication-grade Rust workspace (`datafusion-tpde-jit`) that implements a **pure-Rust PLDI'25 TPDE-style single-pass SSA → native AArch64 (Apple Silicon `MAP_JIT`) compiler backend**, integrates it into **Apache DataFusion 56.0** via a cost-based **`PhysicalOptimizerRule` (`JitFusionRule`)**, and benchmarks it rigorously across **6 brutal evaluation suites** against **5 contenders**:

1. **DataFusion 56.0 Native Vectorized** (Arrow 60.2 compute kernels, baseline)
2. **TPDE-JIT** (Our pure-Rust single-pass SSA → AArch64 `MAP_JIT` compiler in 3 selectable codegen modes: `Branchy`, `Branchless CSEL`, `NeonSimd`)
3. **Cranelift JIT** (`cranelift-jit` / `cranelift-frontend`, benchmark contender only — NOT a dependency of core crates)
4. **Hand-Written Rust AOT** (`-C opt-level=3 -C target-cpu=native`, LLVM `-O3` Roofline upper bound)
5. **DuckDB 2.0.1** (in-memory table on identical 10M-row TPC-H Q6, Q1, and 100K-group SQL at `1T` and `8T`)

### Design Principles
- **Zero C++ / Zero LLVM / Zero Cranelift in core crates**: `tpde-aarch64` and `datafusion-tpde-jit` are 100% pure Rust. Only `jit-bench` pulls `cranelift-*` for apples-to-apples JIT comparison.
- **True PLDI'25 TPDE Single-Pass Philosophy**:
  - Pass 1: Compact typed SSA IR construction + constant folding / CSE-lite.
  - Pass 2: Single-pass reverse-RPO liveness + last-use + loop-depth analysis ($O(|V| + |E|)$).
  - Pass 3: Combined instruction selection + single-pass register allocation with automatic stack spilling (Belady farthest-next-use eviction) + direct 32-bit AArch64 machine code emission into Apple Silicon `MAP_JIT` memory.
  - Target compile latency: **< 50 µs** for typical SQL expression trees and TPC-H Q1/Q6 pipelines!
- **100% SQL & Arrow Correctness**:
  - Exact Arrow null validity bitmaps, including **non-byte-aligned array slice offsets** (`offset % 8 != 0`).
  - Exact SQL 3-valued logic (`NULL AND FALSE = FALSE`, `NULL OR TRUE = TRUE`, `NULL AND TRUE = NULL`, `NOT NULL = NULL`).
  - Safe division by zero (`a / NULLIF(b, 0)` or `CASE WHEN b = 0 THEN NULL ELSE a / b END`), `CASE WHEN`, `IS NULL` / `IS NOT NULL`, and IEEE-754 `NaN` propagation parity with DataFusion 56.0.
- **100% Intellectual Honesty**:
  - Every benchmark verifies bit-for-bit (or tight `1e-9` relative ULP for reassociated floating-point sums) parity against DataFusion 56.0 Native before recording timings.
  - Suite 6 explicitly exposes workloads where JIT loses (memory-bandwidth-bound `SUM(a)`, tiny 500-row one-shot queries, 1M-group LLC-thrashing hash agg) and uses those measurements to calibrate `JitFusionRule`'s cost model.

---

## 2. Workspace Structure

```text
datafusion-tpde-jit/
├── Cargo.toml
├── SPEC.md
├── crates/
│   ├── tpde-aarch64/              # Pure-Rust TPDE single-pass SSA -> AArch64 MAP_JIT backend
│   │   ├── Cargo.toml             # Minimal deps (libc or raw extern "C" only)
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── ir.rs              # Compact typed SSA IR (I64, F64, Bool, Null-aware ops, Loops)
│   │       ├── analysis.rs        # Single-pass liveness, last-use, CSE-lite, reg pressure
│   │       ├── regalloc.rs        # Single-pass GPR/FPR/NEON allocator + stack spill slots
│   │       ├── enc.rs             # Exact 32-bit AArch64 + NEON instruction encoder + label patcher
│   │       ├── mem.rs             # macOS MAP_JIT mmap + pthread_jit_write_protect_np + icache flush
│   │       └── codegen.rs         # Branchy / Branchless(CSEL) / NeonSimd kernel compilers
│   ├── datafusion-tpde-jit/       # DataFusion 56.0 PhysicalOptimizerRule & ExecutionPlans
│   │   ├── Cargo.toml             # datafusion = "56.0.0", arrow = "60.2.0", tpde-aarch64
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── lower.rs           # DataFusion PhysicalExpr -> tpde-aarch64 SSA IR lowering
│   │       ├── exec.rs            # JitProjectionExec, JitFilterProjectExec, JitFusedFilterAggExec
│   │       ├── rule.rs            # Cost-based JitFusionRule (PhysicalOptimizerRule) + plan cache
│   │       └── session.rs         # SessionContext builder helper
│   └── jit-bench/                 # 6 Brutal Evaluation Suites + Cranelift + LLVM-O3 Roofline
│       ├── Cargo.toml             # datafusion, arrow, tpde-aarch64, datafusion-tpde-jit, cranelift-*
│       └── src/
│           ├── main.rs            # CLI runner: --suite all|1|2|3|4|5|6 [--export-tpch <path>]
│           ├── cranelift_ref.rs   # Cranelift JIT contender (expressions, filter+proj, Q6/Q1/HashAgg)
│           ├── aot_roofline.rs    # Hand-written Rust AOT (-O3 target-cpu=native) baselines
│           ├── dataset.rs         # Deterministic generators (10M TPC-H lineitem, dirty NULLs, etc.)
│           ├── suite1_breakeven.rs
│           ├── suite2_depth_spill.rs
│           ├── suite3_selectivity.rs
│           ├── suite4_null_torture.rs
│           ├── suite5_pipeline_tpch.rs
│           └── suite6_adversarial.rs
├── scripts/
│   ├── run_duckdb_tpch.py         # DuckDB 2.0.1 contender on identical 10M TPC-H Q6/Q1/100K-Group
│   └── plot_figures.py            # 3 publication-quality 300-DPI figures
└── docs/
    ├── figures/
    └── deep-dive-report.md
```

---

## 3. Hard Technical Invariants (`tpde-aarch64`)

### 3.1 Apple Silicon `MAP_JIT` & AAPCS64 ABI Safety
1. Executable memory allocation MUST use:
   - `mmap(null_mut(), aligned_len, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANON | MAP_JIT, -1, 0)` where `MAP_JIT = 0x0800` on macOS (`#[cfg(target_os = "macos")]`).
   - Before writing instructions: `pthread_jit_write_protect_np(0)`.
   - After writing instructions (RAII guard so panics restore protection): `pthread_jit_write_protect_np(1)`.
   - Flush instruction cache before execution: `sys_icache_invalidate(ptr, len)`.
   - `Drop` unmaps via `munmap(ptr, aligned_len)`.
2. AAPCS64 ABI compliance:
   - Stack pointer `sp` MUST remain **16-byte aligned** at all times.
   - Frame pointer `x29` and link register `x30` saved/restored in prologue/epilogue (`STP x29, x30, [sp, #-frame_size]!` or equivalent).
   - Every callee-saved GPR (`x19–x28`) and FPR (`d8–d15`) touched by the compiled kernel MUST be saved in prologue and restored in epilogue.
   - Scratch registers `x16` and `x17` (IP0/IP1) and `d30`/`d31` may be reserved as internal assembler scratch registers for large immediates, spill address calculation, and bit-mask tests — NEVER allocated to live SSA values simultaneously.
   - Large stack offsets (> 504 bytes for `STP/LDP` or > 32760 bytes for scaled `LDR/STR`) MUST be materialized safely via `x16`/`x17`.

### 3.2 Three Codegen Modes (`CodegenMode`)
- **`Branchy`**: Scalar loop using conditional branches (`B.cond`, `CBZ`/`CBNZ`) for filter short-circuiting and `CASE WHEN` / masked accumulation.
- **`Branchless`**: Scalar loop using predicated `CSEL` / `FCSEL` instructions — **zero data-dependent branches** inside filter predicates, `CASE WHEN`, and low-cardinality accumulation (eliminates the 50% selectivity branch-misprediction cliff!).
- **`NeonSimd`**: 128-bit NEON (`v0–v31`, 2-wide `f64` / `i64` vector lanes) fused loop processing 2 rows per iteration with `FADD.2D`, `FSUB.2D`, `FMUL.2D`, `FDIV.2D`, `FMLA.2D`, `FCMGT.2D`, `FCMGE.2D`, `FCMEQ.2D`, `ADD.2D`, `SUB.2D`, `CMGT.2D`, `CMEQ.2D`, `AND.16B`, `ORR.16B`, `BSL.16B`, and horizontal `FADDP Dd, Vn.2D` reduction, plus a scalar tail loop for `len % 2 != 0`.
  - **CRITICAL ARMv8-A ISA FACT**: ARMv8-A NEON does **not** have a native 2×64-bit integer multiply instruction (`MUL Vd.2D` does not exist!). Handle `i64` multiplication cleanly by extracting lanes to scalar GPRs (`UMOV`/`MUL`/`INS`) or automatically using Branchless scalar for `i64`-multiply kernels while running full 2-wide NEON on all `f64` expressions, TPC-H Q6, TPC-H Q1, and `i64` add/sub/cmp kernels! Never emit an undefined opcode.

### 3.3 Register Allocation & Automatic Stack Spilling (Suite 2 Requirement)
- Allocatable pool:
  - GPRs: `x9–x15` (7 caller-saved) + `x19–x28` (10 callee-saved) = 17 allocatable GPRs (`x0–x7` args/temps, `x16–x17` scratch, `x18` RESERVED on macOS Apple Silicon — **NEVER TOUCH `x18`!**).
  - FPRs/NEON: `d0–d7`, `d16–d29` (22 caller-saved) + `d8–d15` (8 callee-saved) = 30 allocatable FPRs (`d30–d31` scratch).
- **NEVER TOUCH `x18`** on macOS ARM64 (Apple platform register!).
- When expression depth or live-variable fan-out exceeds physical registers (e.g., Suite 2 with `D = 32` or `40+` live values), the single-pass allocator MUST spill the live value with the farthest next use to a stack spill slot `[x29, #-slot_offset]` (or `[sp, #slot_offset]`), record `spill_slots` in `CompileStats`, and reload it transparently on use.

### 3.4 Complete Kernel Families
1. **Fused Expression Projection (`CompiledExprKernel`)**:
   - Evaluates an expression tree (`i64`, `f64`, `bool`) over $K$ input Arrow columns (`data_ptrs: *const *const u8`, `null_ptrs: *const *const u8`, `bit_offsets: *const usize`, `len: usize`) into an output buffer + output validity bitmap (if any input or op can produce NULL).
   - Fast path when `has_any_nulls == false`: emits pure branchless/NEON arithmetic loop with zero null bitmap loads/stores!
   - Nullable path when `has_any_nulls == true` or `NULLIF`/div-by-zero is present: tracks validity bit (`0` = NULL, `1` = VALID) per SSA value in a GPR, handles SQL 3-valued logic (`AND`, `OR`, `NOT`, `CASE WHEN`, `IS NULL`, `IS NOT NULL`), handles arbitrary non-byte-aligned `bit_offset`, and writes exact Arrow LSB-first validity bits to output bitmap.
2. **Fused Filter + Projection (`CompiledFilterProjectKernel`)**:
   - Evaluates compound predicate + one or more output expressions in a single loop, writing dense surviving rows directly to pre-allocated output buffers and returning `out_len: usize`.
   - Zero intermediate `BooleanArray` / `take` kernel allocations!
3. **Fused Filter + Projection + HashAggregate (`CompiledFusedFilterAggKernel`)**:
   - **Global Aggregation Mode** (e.g., TPC-H Q6): Accumulates `SUM`/`COUNT`/`MIN`/`MAX` strictly in ARM64 registers across the entire batch (`0` memory writes inside the loop!), flushing final scalar accumulators to an output struct once per batch.
   - **Direct-Indexed Grouped Aggregation Mode** (e.g., TPC-H Q1): Computes compact group ID `gid` (e.g. `returnflag_code * 4 + linestatus_code`, `< max_direct_groups`) directly into an L1-resident accumulator array, updating multiple aggregates (`SUM`, `COUNT`, `AVG` via `(sum, count)`, `MIN`, `MAX`) in one fused loop with zero intermediate filtered columns!
   - **Open-Addressing Hash Grouped Aggregation Mode** (e.g., 100K-group & 1M-group `GROUP BY k`): Inline JIT-emitted Fibonacci multiplicative hash (`(key * 0x9E3779B97F4A7C15) >> shift`) + linear probing directly in native AArch64 over a pre-allocated power-of-2 slot table (`struct HashSlot { key: i64, occupied: u64, sum: f64, count: i64 }`), dynamically resizable on the Rust side if load factor > 0.65 (or sized cleanly per partition). Supports multiple aggregates (`SUM`, `COUNT`, `MIN`, `MAX`) in one pass!

---

## 4. Apache DataFusion 56.0 Integration (`datafusion-tpde-jit`)

- Dependencies: `datafusion = "56.0.0"`, `arrow = "60.2.0"`, `tpde-aarch64`, `tokio`, `futures`.
- **`JitFusionRule`** implements `datafusion::physical_optimizer::PhysicalOptimizerRule`:
  - Bottom-up recursive rewrite of physical `ExecutionPlan` trees.
  - Matches:
    1. `AggregateExec` (mode `Partial` or `Single`, grouping by supported integer/dictionary/compact-key columns or empty global `GROUP BY`, aggregates `SUM`/`COUNT`/`AVG`/`MIN`/`MAX`) optionally over `ProjectionExec` and/or `FilterExec` → replaces the entire sub-pipeline with **`JitFusedFilterAggExec`**!
       - **Multi-core (`8T`) preservation**: Because `AggregateExec(Partial)` sits beneath `RepartitionExec(Hash)` → `AggregateExec(FinalPartitioned)`, replacing the `Partial` stage with `JitFusedFilterAggExec` automatically runs across all `target_partitions` cores in parallel, emitting partial aggregate batches (`SUM`, `COUNT`, etc., or exact `AggregateExec` intermediate state schema!) that DataFusion's standard `FinalPartitioned` stage merges with zero changes!
       - Verify carefully that `JitFusedFilterAggExec`'s output schema and accumulator state columns match DataFusion 56.0's `AggregateExec(Partial)` schema (e.g., for `AVG`, emit `count` + `sum` intermediate columns; for `SUM`, emit `sum`; for `COUNT`, emit `count`), OR for single-stage queries emit final output schema directly! Write explicit unit tests verifying `SessionContext` SQL execution with `target_partitions = 1` AND `target_partitions = 8` matches native DataFusion 56.0 bit-for-bit!
    2. `ProjectionExec` over `FilterExec` → **`JitFilterProjectExec`** (when filter + projection expressions are JIT-eligible and pass cost threshold).
    3. Standalone `ProjectionExec` (when total expression ops `>= config.min_expr_ops`) → **`JitProjectionExec`**.
  - Cost-based guardrails (`JitConfig`):
    - `min_expr_ops: usize` (default `3`; skip trivial single-column `a + 1` or `SUM(a)` unless pipeline fusion applies or forced for benchmarks).
    - `min_rows_threshold: usize` (skip JIT compilation if exact input row statistics `< min_rows_threshold`, avoiding compile overhead on tiny one-shot tables; benchmark can toggle `force_jit: true` to measure the exact break-even curve!).
    - `bypass_cache: bool` (when `false`, caches compiled kernels by canonical expression/plan signature so warm queries incur `0 µs` compile time; when `true`, forces fresh compilation to measure cold compile latency).
    - Fallback safety: Any unsupported DataFusion expression, data type (e.g., complex UTF-8 regex, Decimal256, Struct), or aggregate function gracefully leaves the original DataFusion plan untouched.

---

## 5. The 6 Brutal Evaluation Suites (`jit-bench`)

All suites run in `--release` with `RUSTFLAGS="-C target-cpu=native"` (so Rust AOT Roofline and DataFusion/Arrow SIMD both get full Apple M5 ARMv8.5+/NEON instructions!). Every single test case MUST assert exact correctness against DataFusion 56.0 Native before logging timings. Report median of at least 5 timed runs (after 1–2 warmup runs for steady-state execution, and separate **true cold compile + execute** measurements where specified).

### Suite 1 — Compile-Time Break-Even Cliff (`docs/suite1_breakeven.csv`)
- **Expression**: `(a * b + c - d) * 0.5 + (a - c) * (b + 1.5)` (non-trivial `f64` fused expression tree, ~10 ops).
- **Row counts**: `1_000`, `10_000`, `100_000`, `1_000_000`, `10_000_000`.
- **Contenders**:
  - `DataFusion-Native`
  - `TPDE-JIT (Branchless)`
  - `TPDE-JIT (NeonSimd)`
  - `Cranelift-JIT`
  - `Rust-AOT (-O3)` (compile = 0 µs reference)
- **Columns**: `rows,contender,compile_us,exec_us,cold_total_us,warm_total_us,ir_ops,code_bytes,speedup_cold_vs_df,speedup_warm_vs_df`.
- **Goal**: Pinpoint exact `TPDE-JIT` compile latency (`< 50 µs`) vs `Cranelift-JIT` (`ms`-range) and the exact row count where cold end-to-end `TPDE-JIT` overtakes `DataFusion-Native`!

### Suite 2 — Expression Depth & Register Spilling Wall (`docs/suite2_depth_spill.csv`)
- **Workload**: Synthetic algebraic DAGs of depth / op count `D ∈ {1, 2, 4, 8, 16, 32}` PLUS an explicit **`Spill48`** stress DAG (`48` simultaneously live `f64` subexpressions forcing stack spills on ARM64's 30 allocatable FPRs!).
- **Batch sizes**: `8_192` (L1-resident) and `65_536` (L2-spilling), total `4_000_000` rows per run.
- **Contenders**: `DataFusion-Native`, `TPDE-JIT (Branchless)`, `TPDE-JIT (NeonSimd)`, `Cranelift-JIT`, `Rust-AOT (-O3)`.
- **Columns**: `batch_size,depth_label,expr_ops,contender,compile_us,exec_ms,throughput_mrows_s,spill_slots,speedup_vs_df`.
- **Goal**: Quantify how Arrow vectorized intermediate column materialization collapses with depth `D` while TPDE-JIT stays flat in registers, AND measure the exact cost of register spilling at `Spill48`!

### Suite 3 — Selectivity & Branch-Misprediction Gauntlet (`docs/suite3_selectivity.csv`)
- **Workload**: `SELECT SUM(a * b + c) FROM t WHERE p1 > thresh AND p2 < 0.8` on `10_000_000` uniform-random rows (unpredictable branches!).
- **Selectivities**: `0.1%`, `1%`, `5%`, `10%`, `25%`, `50%`, `75%`, `90%`, `99%`.
- **Contenders**: `DataFusion-Native`, `TPDE-JIT (Branchy)`, `TPDE-JIT (Branchless CSEL)`, `TPDE-JIT (NeonSimd)`, `Cranelift-JIT`, `Rust-AOT (-O3)`.
- **Columns**: `selectivity_pct,contender,exec_ms,throughput_mrows_s,speedup_vs_df`.
- **Goal**: Expose the classic **50% selectivity branch-misprediction mountain** in `Branchy` and prove how `Branchless CSEL` & `NeonSimd` flatten it!

### Suite 4 — Dirty Real-SQL Torture (`docs/suite4_null_torture.csv`)
- **Workload**: Realistic dirty SQL expression combining 3-valued logic, `CASE WHEN`, and div-by-zero protection:
  `CASE WHEN (flag_a > 0 AND flag_b < 50) OR flag_c IS NULL THEN (a * b + c) / NULLIF(d, 0.0) ELSE (a - b) * 0.25 END`
- **Torture Matrix**:
  - NULL densities: `0%`, `1%`, `10%`, `50%`, `99%`
  - Sliced Arrow arrays with non-byte-aligned offsets: `offset = 0`, `offset = 3`, `offset = 7`, `offset = 13`
  - Edge values injected: `d = 0.0`, `NaN`, `-0.0`, `i64::MAX`, `i64::MIN`
- **Contenders**: `DataFusion-Native`, `TPDE-JIT (Branchless)`, `Cranelift-JIT`, `Rust-AOT (-O3)`.
- **Columns**: `null_pct,slice_offset,contender,exec_ms,throughput_mrows_s,exact_match,speedup_vs_df`.
- **Goal**: Prove 100% SQL semantic parity (zero silent bugs!) while showing performance under heavy NULL bitmaps vs fast no-null path.

### Suite 5 — Full Pipeline Fusion: TPC-H Q6, Q1 & High-Card 100K-Group (`docs/suite5_pipeline_tpch.csv` + `docs/suite5_duckdb.csv`)
- **Dataset**: Deterministic `10_000_000`-row TPC-H-like `lineitem` in-memory table:
  - `l_shipdate: i64` (days since epoch, spanning 1992–1998)
  - `l_discount: f64` (`0.00..=0.10` step `0.01`)
  - `l_quantity: f64` (`1.0..=50.0`)
  - `l_extendedprice: f64` (`1000.0..=100000.0`)
  - `l_tax: f64` (`0.00..=0.08` step `0.01`)
  - `l_returnflag: i64` (`0=A, 1=N, 2=R`)
  - `l_linestatus: i64` (`0=F, 1=O`)
  - `l_partkey: i64` (`0..100_000` for high-cardinality 100K-group hash agg!)
- **3 End-to-End Real DataFusion 56.0 SQL Queries** (tested at **BOTH `1T` and `8T`**):
  1. **TPC-H Q6** (Filter + Global Fused Agg):
     ```sql
     SELECT SUM(l_extendedprice * l_discount) AS revenue
     FROM lineitem
     WHERE l_shipdate >= 8766 AND l_shipdate < 9131
       AND l_discount >= 0.05 AND l_discount <= 0.07
       AND l_quantity < 24.0
     ```
  2. **TPC-H Q1** (Filter + 4-Group Direct-Indexed Multi-Agg):
     ```sql
     SELECT l_returnflag, l_linestatus,
            SUM(l_quantity) AS sum_qty,
            SUM(l_extendedprice) AS sum_base_price,
            SUM(l_extendedprice * (1.0 - l_discount)) AS sum_disc_price,
            SUM(l_extendedprice * (1.0 - l_discount) * (1.0 + l_tax)) AS sum_charge,
            COUNT(l_quantity) AS count_order
     FROM lineitem
     WHERE l_shipdate <= 10471
     GROUP BY l_returnflag, l_linestatus
     ```
  3. **High-Card 100K-Group** (Filter + Open-Addressing Hash Agg):
     ```sql
     SELECT l_partkey,
            SUM(l_extendedprice * (1.0 - l_discount)) AS net_rev,
            COUNT(l_quantity) AS cnt
     FROM lineitem
     WHERE l_quantity < 40.0
     GROUP BY l_partkey
     ```
- **Contenders**:
  - `DataFusion-Native` (real SQL via `SessionContext`)
  - `DataFusion+TPDE-JIT (Branchless)` (real SQL via `SessionContext` with `JitFusionRule`!)
  - `DataFusion+TPDE-JIT (NeonSimd)` (real SQL via `SessionContext` with `JitFusionRule`!)
  - `Cranelift-JIT` (compiled equivalent pipeline on identical Arrow batches)
  - `Rust-AOT (-O3)` (hand-written LLVM `-O3` Roofline on identical Arrow batches)
  - `DuckDB 2.0.1` (`scripts/run_duckdb_tpch.py` on the exact exported Parquet loaded into an in-memory DuckDB table, both `1T` and `8T`!)
- **Columns**: `query,threads,contender,compile_us,exec_ms,speedup_vs_df,verified`.

### Suite 6 — Honest Adversarial Suite: Where JIT Loses (`docs/suite6_adversarial.csv`)
- **3 Adversarial Workloads**:
  1. `MemBW-Sum`: `SELECT SUM(a) FROM t` on `10M` rows (pure DRAM bandwidth bound — JIT cannot beat Arrow SIMD memory bandwidth).
  2. `Tiny-500-Cold`: Complex `D=8` expression on only `500` rows, cold (compile time dominates execution time; proves why `min_rows_threshold` is essential!).
  3. `LLC-Thrash-1M-Groups`: `SELECT k, SUM(a * b) FROM t GROUP BY k` with `1_000_000` random groups over `10M` rows (dominated by L3 cache misses on hash-table probes, not expression compute!).
- **Contenders**: `DataFusion-Native`, `TPDE-JIT (Force-On)`, `TPDE-JIT (Cost-Guarded JitFusionRule)`, `Cranelift-JIT`, `Rust-AOT (-O3)`.
- **Goal**: Show honest losses for `Force-On` JIT and verify that our cost-guarded `JitFusionRule` automatically falls back or breaks even!

---

## 6. Verification & Fuzz Testing Requirements

Before any benchmark runs, `cargo test --workspace` MUST pass 100% including:
1. **Encoder & `MAP_JIT` Unit Tests**: Test every AArch64 scalar and NEON instruction emitted (`ADD`, `SUB`, `MUL`, `SDIV`, `FADD`, `FMUL`, `FMADD`, `CSEL`, `FCSEL`, `BSL`, `FADDP`, large 64-bit immediates, branch patching, stack spills).
2. **`proptest` Randomized Expression Fuzzer** (at least 256 random expression trees!):
   - Randomly generates trees of depth 1..=10 (and wide DAGs up to 50 live values) with `i64`/`f64`/`bool`, `CASE WHEN`, `NULLIF`, random NULL bitmaps (`0%..99%`), and random slice offsets (`0..31`).
   - Compiles with `Branchy`, `Branchless`, and `NeonSimd`, runs on random Arrow `RecordBatch`es, and asserts **exact equality** (including null bitmap bits and `NaN` bit/is_nan semantics!) against DataFusion 56.0 `PhysicalExpr::evaluate`.
3. **End-to-End DataFusion 56.0 SQL Parity Tests**:
   - Verifies `EXPLAIN` output explicitly contains `JitProjectionExec`, `JitFilterProjectExec`, and `JitFusedFilterAggExec` when `JitFusionRule` is registered!
   - Verifies exact query results on `target_partitions = 1` AND `target_partitions = 8` for TPC-H Q6, Q1, 100K-group HashAgg, and dirty NULL SQL.
4. **Clean Build Hygiene**:
   - `cargo clippy --workspace --all-targets -- -D warnings` passes with **0 warnings**.
   - Zero hardcoded personal paths (`/Users/...`) or secrets anywhere in code, tests, scripts, or docs.

---

## 7. Visualization (`scripts/plot_figures.py`)

Generate 3 crisp, publication-quality 300-DPI PNG figures under `docs/figures/`:
1. **`fig1_compile_breakeven_and_depth.png`** (2 panels):
   - Left: Suite 1 Cold End-to-End Latency (log-log) + Compile-Time Bar Inset (`TPDE < 50 µs` vs `Cranelift ms`).
   - Right: Suite 2 Expression Depth `D=1..32 + Spill48` Speedup vs DataFusion Native (`8K` vs `64K` batch sizes).
2. **`fig2_selectivity_and_null_torture.png`** (2 panels):
   - Left: Suite 3 Selectivity Curve (`0.1%..99%`) exposing the 50% `Branchy` misprediction mountain vs flat `Branchless CSEL` / `NeonSimd` / `Rust-AOT`.
   - Right: Suite 4 Dirty SQL Throughput across `0%..99%` NULL densities & unaligned slice offsets.
3. **`fig3_tpch_pipeline_and_adversarial.png`** (2 panels):
   - Left: Suite 5 TPC-H Q6, Q1, and 100K-Group Execution Time (`1T` & `8T`) across all 5 contenders (`DataFusion Native`, `TPDE-JIT`, `Cranelift-JIT`, `Rust-AOT`, `DuckDB 2.0.1`).
   - Right: Suite 6 Honest Adversarial Comparison (`MemBW-Sum`, `Tiny-500-Cold`, `LLC-Thrash-1M-Groups`) showing `Force-On` vs `Cost-Guarded JitFusionRule`.

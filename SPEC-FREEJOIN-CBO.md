# `SPEC-FREEJOIN-CBO.md` — SIGMOD'23 Free Join (WCOJ + COLT) + SIGMOD'06 DPccp CBO + Bloom SIP inside `datafusion-tpde-jit`

## 1. Objective

Extend `datafusion-tpde-jit` from a single-table TPDE ARM64 JIT engine into a **complete Umbra / LingoDB-class pure-Rust multi-table execution & optimization stack on Apache DataFusion 56.0** by adding:

1. **`crates/datafusion-freejoin-cbo`** (pure Rust, zero C++/LLVM/Cranelift):
   - **Statistics & Cardinality Estimator** (per-column NDV, min/max, null fraction, top-K MCV heavy hitters + controlled misestimation ablation hook);
   - **Join Hypergraph Extractor + Cycle Detector** (automatically distinguishes cyclic cores like Triangle / 4-Cycle / 4-Clique / Bowtie from acyclic Star/Snowflake trees);
   - **Moerkotte & Neumann DPccp (SIGMOD'06)** join-order optimizer over connected subgraph complement pairs (`u64` bitsets, zero Cartesian cross-products);
   - **Cache-Line BlockedBloom SIP (Sideways Information Passing)** semi-join filter built on selective Build sides and pushed down into Probe scans;
   - **SIGMOD'23 COLT (Column-Oriented Lazy Trie)** + **Unified Free Join WCOJ Engine (`FreeJoinExec`)** with minimum-cardinality-driven multi-way intersection (strict AGM bound, zero $O(N^{1.5})$ intermediate materialization!), fused top-level aggregation (`COUNT`/`SUM`), and **Morsel-Driven `1T` & `8T` multi-core execution**;
   - **DataFusion 56.0 `PhysicalOptimizerRule` (`FreeJoinCboRule`)** that seamlessly rewrites cyclic joins to `FreeJoinExec`, acyclic multi-way joins to DPccp + Bloom SIP, and guards low-benefit 2-table joins against WCOJ overhead — composing cleanly with `JitFusionRule`!
2. **`crates/freejoin-bench`** + **`scripts/run_duckdb_freejoin.py`** + **`scripts/plot_freejoin_figures.py`**:
   - **4 Brutal Evaluation Suites (J1–J4)** comparing `DataFusion-56-Native`, `DuckDB-2.0.1`, `Textbook-Eager-Trie-WCOJ`, `Naive-LeftDeep`, `DPccp-CBO`, `DPccp + Bloom-SIP`, and **`FreeJoin-COLT + SIP`** at `1T` & `8T` with **100% exact parity verification** (`verified = true`)!

---

## 2. Workspace Additions

Add two new workspace members to `Cargo.toml`:
- `crates/datafusion-freejoin-cbo`
- `crates/freejoin-bench`

Keep all existing `tpde-aarch64`, `datafusion-tpde-jit`, and `jit-bench` crates, tests, and CSVs 100% intact and green!

```text
crates/datafusion-freejoin-cbo/
├── Cargo.toml           # datafusion = "56.0.0", arrow = "60.2.0", futures, tokio
└── src/
    ├── lib.rs
    ├── stats.rs         # TableStats, ColumnStats (NDV, min/max, top-K MCV), cardinality estimator
    ├── hypergraph.rs    # Multi-way equi-join hypergraph extraction & cycle detection
    ├── dpccp.rs         # Moerkotte-Neumann SIGMOD'06 DPccp (EmitCsg / EnumerateCsgRec / EmitCsgCmp)
    ├── sip.rs           # 64B cache-line BlockedBloomFilter + SipFilterExec semi-join pushdown
    ├── colt.rs          # SIGMOD'23 Column-Oriented Lazy Trie (COLT) + Textbook Eager Sorted Trie baseline
    ├── freejoin.rs      # Unified FreeJoinExec (Morsel-Driven 1T/8T WCOJ + hybrid star + fused COUNT/SUM)
    ├── rule.rs          # DataFusion 56.0 PhysicalOptimizerRule (FreeJoinCboRule) + CboConfig
    └── session.rs       # Helper to build SessionContext with FreeJoinCboRule (+ optional JitFusionRule)
```

---

## 3. Core Algorithmic & Engineering Invariants

### 3.1 `dpccp.rs` — True Moerkotte-Neumann DPccp (SIGMOD'06)
- Represent relation subsets as `u64` bitmasks (`n <= 32` relations).
- Implement canonical `EmitCsg` / `EnumerateCsgRec` / `EmitCsgCmp` / `EnumerateCmpRec` generating ONLY connected subgraph complement pairs `(S1, S2)` where `S1` and `S2` are connected and share at least one join hyperedge!
- Cost model estimates:
  - `build_cost + probe_cost + output_card`
  - **SIP-aware cost**: when a selective dimension side feeds a Bloom Filter to a large fact probe side, discounts probe cost proportionally to `(1 - bloom_pass_rate)`.
- Include a dedicated unit test verifying DPccp finds the exact global optimum on 5–10 table star, chain, and snowflake join graphs AND matches exhaustive enumeration on small graphs (`n <= 8`) while finishing in `< 200 µs`!

### 3.2 `sip.rs` — 64B BlockedBloom Semi-Join Pushdown
- Single cache-line (64 bytes = `8 × u64`) BlockedBloom filter with 10 bits/key (`< 1%` FPR):
  - `insert(key: i64)` / `contains(key: i64) -> bool` using fast Fibonacci multiplicative hash (`key.wrapping_mul(0x9E3779B97F4A7C15)`).
  - Batch probe `filter_batch(keys: &[i64], out_mask: &mut Vec<bool>)` / `filter_record_batch` producing Arrow `BooleanArray` + `arrow::compute::filter_record_batch` (or fast tight index gather!).
- Works safely across multi-partition `8T` DataFusion execution: shared `Arc<OnceLock<BlockedBloomFilter>>` populated once when the Build side completes, then read lock-free by all 8 Probe partitions!

### 3.3 `colt.rs` — SIGMOD'23 Column-Oriented Lazy Trie (COLT)
- Stores each input relation as flat `Vec<Vec<i64>>` (or Arrow `Int64Array` / `Float64Array` slices) + row permutation indices `Vec<u32>`.
- **Lazy Trie Construction (SIGMOD'23 Core Innovation!)**:
  - Level 0 (root) builds a compact open-addressing hash index (or sorted run directory) on the first join variable ONLY.
  - Deeper levels (`level >= 1`, e.g. `b` given `a`, or `c` given `(a, b)`) remain **UNINDEXED raw slices of row IDs** until actually probed by a parent key!
  - On first probe of a parent key: if the slice has `<= 16` rows, scan linearly in L1 (zero allocation!); if `> 16` rows, lazily index ONLY that slice into a compact local hash/sorted table and cache it (using thread-safe interior synchronization or pre-partitioned per-worker lazy slots for `8T` lock-free parallel execution!).
- Also provide **`EagerSortedTrie`** (textbook Leapfrog Triejoin baseline that eagerly sorts the entire relation lexicographically upfront by `(k0, k1, ...)`!) so Suite J1 & J3 honestly compare **COLT Lazy Trie** vs **Textbook Eager Trie**!

### 3.4 `freejoin.rs` — Unified Free Join (`FreeJoinExec`)
- **Multi-Way Minimum-Set-Driven WCOJ Intersection**:
  - Given a variable order `[v_0, v_1, ..., v_{k-1}]` (automatically chosen by degree/cardinality heuristic for cyclic cores!):
  - At each variable level `v_j`, inspect all participating relations' current slice lengths (`len_0, len_1, ...`), pick the **minimum-cardinality relation** as the driver, iterate its distinct/matching keys for `v_j`, and probe all other relations at level `v_j` via COLT!
  - Strictly obeys the **AGM bound** — **zero $O(N^{1.5})$ intermediate tuple explosion**!
- **Hybrid Cyclic + Star Execution (Suite J3)**:
  - Outer dimension tables attached to vertices of the cyclic core are indexed into compact hash maps + **BlockedBloom SIP** filters applied while building/probing the cyclic core, and payload columns (`weight`, `score`) are fetched directly on surviving vertices!
- **Fused Top-Level Aggregation**:
  - Supports fusing `COUNT(*)` and `SUM(expr)` (such as `SUM(v_src.weight * v_dst.score)`) directly into the innermost Free Join loop — outputting exact final/partial Arrow `RecordBatch`es with zero intermediate tuple materialization!
- **Morsel-Driven `1T` & `8T` Parallel Execution**:
  - Splits the outermost driving variable's key range into fine-grained morsels (e.g., `64` keys per morsel via `AtomicUsize` work-stealing!) so even **heavily skewed power-law hub graphs** balance cleanly across all 8 cores!
- **DataFusion 56.0 `ExecutionPlan` Integration**:
  - `FreeJoinCboRule` implements `datafusion::physical_optimizer::PhysicalOptimizerRule`.
  - Recognizes multi-way `HashJoinExec` trees in real DataFusion SQL plans:
    - Cyclic join → rewrites to `FreeJoinExec` (visible in `EXPLAIN` as `FreeJoinExec`!).
    - Acyclic multi-way join (`>= 3` tables) → applies DPccp reordering + Bloom SIP injection (`SipFilterExec` visible in `EXPLAIN`!).
    - Acyclic 2-table join without strong selective SIP benefit → leaves standard DataFusion `HashJoinExec` untouched unless forced (`force_wcoj: true` for Suite J4 adversarial comparison!).
  - Must handle `reset_plan_states()` cleanly for repeated executions!

---

## 4. The 4 Brutal Evaluation Suites (`crates/freejoin-bench`)

CLI: `freejoin-bench --suite all|1|2|3|4 [--export-dir /tmp/freejoin-data]`

Every single suite MUST assert **100% exact parity** (`verified = true`) against DataFusion 56.0 Native AND export deterministic Parquet files + `manifest.json` (containing exact reference answers) so `scripts/run_duckdb_freejoin.py` runs **DuckDB 2.0.1** on the **EXACT same tables & SQL**!

### Suite J1 — Cyclic Join Slaughterhouse (`docs/suite_j1_cyclic.csv`)
- **Dataset**: Deterministic **power-law / skewed hub graph** (realistic social/web topology with high-degree hubs that destroy Binary Hash Join with $O(N^{1.5})$ intermediate blowup, while remaining small enough that DataFusion & DuckDB finish in seconds rather than OOMing — e.g., `~100,000`–`150,000` directed edges across `~10,000`–`20,000` vertices with realistic hub degrees + controlled triangle/clique density!).
  - Double-check scale so DataFusion Native finishes each cyclic query within `0.1s–8s` (no infinite hang, crisp dramatic `10×–500×` speedup gap!).
- **4 Cyclic Queries** (tested at **`1T` and `8T`**):
  1. **`Triangle`**: `SELECT COUNT(*) FROM e1 JOIN e2 ON e1.dst = e2.src JOIN e3 ON e2.dst = e3.src AND e3.dst = e1.src`
  2. **`4-Cycle`**: `SELECT COUNT(*) FROM e1 JOIN e2 ON e1.dst = e2.src JOIN e3 ON e2.dst = e3.src JOIN e4 ON e3.dst = e4.src AND e4.dst = e1.src`
  3. **`4-Clique`**: 6-way cyclic join on 4 vertices (`a < b < c < d` oriented edges so output is crisp & well-defined, `COUNT(*)`)
  4. **`Bowtie`**: 5-way cyclic join (two triangles sharing hub vertex `c`, `COUNT(*)`)
- **Contenders**: `DataFusion-56-Native`, `Textbook-Eager-WCOJ`, **`FreeJoin-COLT (WCOJ)`**, `DuckDB-2.0.1` (via Python script).
- **Columns**: `query,threads,contender,exec_ms,intermediate_rows,speedup_vs_df,verified`.

### Suite J2 — Acyclic 5-Table Star/Snowflake CBO + SIP + Misestimation Ablation (`docs/suite_j2_cbo_sip.csv`)
- **Dataset**: Deterministic 5-table TPC-H Q5-style star/snowflake schema:
  - `lineitem_fact` (`2,000,000` rows: `orderkey, custkey, suppkey, nationkey, extendedprice, discount`)
  - `customer` (`100,000` rows: `custkey, nationkey, mktsegment`)
  - `supplier` (`20,000` rows: `suppkey, nationkey, tier`)
  - `nation` (`25` rows: `nationkey, regionkey`)
  - `region` (`5` rows: `regionkey, code`)
- **Query**: 5-table filtered join + `SUM(extendedprice * (1.0 - discount))` where selective filters on `region`, `supplier`, and `customer` leave ~1%–3% of fact rows qualifying!
- **Contenders (`1T` & `8T`)**:
  1. `Naive-LeftDeep-NoCBO` (deliberately worst left-deep order joining large fact first without reordering)
  2. `DataFusion-56-Native`
  3. `DPccp-CBO-Only` (optimal DPccp plan, no Bloom SIP)
  4. **`DPccp-CBO + Bloom-SIP`** (optimal DPccp plan + BlockedBloom semi-join pushdown into `lineitem_fact`!)
  5. `DPccp-Misest-100x` (same CBO engine with deliberate 100× inverted cardinality misestimation — empirically proves the cost of bad stats!)
  6. `DuckDB-2.0.1`
- **Columns**: `query,threads,contender,plan_us,exec_ms,sip_prune_pct,speedup_vs_df,verified`.

### Suite J3 — Hybrid Cyclic + Star (`Free Join` Home Turf! `docs/suite_j3_hybrid.csv`)
- **Query**: Cyclic Triangle core (`e1(a,b) ⋈ e2(b,c) ⋈ e3(a,c)`) joined with 2 filtered vertex attribute tables (`v_src(id, tier, weight)` WHERE `tier = 1` AND `v_dst(id, region, score)` WHERE `region <= 2`) computing `SUM(v_src.weight * v_dst.score)` and `COUNT(*)`!
- **Contenders (`1T` & `8T`)**: `DataFusion-56-Native`, `Textbook-Eager-WCOJ`, **`FreeJoin-COLT + SIP`**, `DuckDB-2.0.1`.
- **Columns**: `query,threads,contender,exec_ms,speedup_vs_df,verified`.

### Suite J4 — Honest Adversarial Suite: Acyclic 2-Table Join (`docs/suite_j4_adversarial.csv`)
- **Workload**: Plain acyclic 2-table equi-join (`1,000,000` probe rows × `100,000` build rows, 50% match rate, `SUM(probe.val * build.rate)`).
- **Contenders (`1T` & `8T`)**:
  1. `DataFusion-56-Native`
  2. `Forced-WCOJ-Trie` (explicitly shows Trie overhead losing on plain acyclic 2-table join!)
  3. **`FreeJoin-CBO (Cost-Guarded)`** (automatically detects acyclic 2-table join and stays on fast Hash Join — zero regression!)
  4. `DuckDB-2.0.1`
- **Columns**: `workload,threads,contender,exec_ms,speedup_vs_df,used_wcoj,verified`.

---

## 5. Visualization (`scripts/plot_freejoin_figures.py`)

Generate 2 crisp, publication-quality 300-DPI PNG figures under `docs/figures/`:
1. **`fig4_wcoj_cyclic_and_hybrid.png`** (2 panels):
   - Left: Suite J1 Cyclic Joins (`Triangle`, `4-Cycle`, `4-Clique`, `Bowtie` at `8T`, log scale ms) comparing `DataFusion-56`, `DuckDB 2.0.1`, `Eager-WCOJ`, and **`FreeJoin-COLT`** (with intermediate row blowup annotations!).
   - Right: Suite J3 Hybrid Cyclic + Star (`1T` & `8T`) showing **`FreeJoin-COLT + SIP`** beating both binary joins and eager WCOJ.
2. **`fig5_dpccp_cbo_sip_and_adversarial.png`** (2 panels):
   - Left: Suite J2 5-Table Star/Snowflake CBO Ablation (`Naive-LeftDeep` vs `DPccp-Misest-100x` vs `DataFusion-56` vs `DPccp-CBO` vs **`DPccp + Bloom-SIP`** vs `DuckDB 2.0.1` at `1T` & `8T`).
   - Right: Suite J4 Honest Adversarial 2-Table Join (`DataFusion-56` vs `Forced-WCOJ-Trie` vs **`Cost-Guarded FreeJoin-CBO`** vs `DuckDB 2.0.1`).

---

## 6. Verification Requirements

1. Exhaustive unit & `proptest` randomized tests in `datafusion-freejoin-cbo`:
   - DPccp optimal-plan equivalence against exhaustive search on random 3..8-table connected join graphs;
   - BlockedBloom zero false-negative property (`proptest`);
   - COLT & `FreeJoinExec` exact parity against DataFusion 56.0 SQL on random cyclic (Triangle, 4-Cycle, 4-Clique) and hybrid graphs at BOTH `1T` & `8T` (including duplicate edges, empty tables, skewed hubs, and repeated `reset_plan_states()` runs!).
   - `EXPLAIN` verification confirming `FreeJoinExec` fires on cyclic SQL and `SipFilterExec` fires on star SQL, and composes cleanly in the same `SessionContext` with `JitFusionRule`!
2. `cargo test --workspace` passes 100% (all existing TPDE-JIT tests + all new Free Join / CBO tests).
3. `cargo clippy --workspace --all-targets -- -D warnings` passes with 0 warnings.
4. `RUSTFLAGS="-C target-cpu=native" cargo build --release --workspace` succeeds cleanly.
5. Smoke-test `scripts/run_duckdb_freejoin.py` and `scripts/plot_freejoin_figures.py` on a small `/tmp` fixture; do NOT run the full-scale host benchmark yet (I will run it myself on Apple M5!).

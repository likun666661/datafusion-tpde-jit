# `SPEC-PERF-PASS.md` — Surgical AArch64 Microarchitecture Optimization Pass (v2)

## Goal

Eliminate all 6 verified microarchitectural & Rust-wrapper bottlenecks discovered by `sample` CPU profiling and code inspection of v1, pushing `datafusion-tpde-jit` on Apple M5 close to hardware DRAM/pipeline Roofline **without sacrificing 100% SQL/Arrow/NaN/NULL correctness or sub-50 µs compilation speed**.

**Non-negotiable invariants**:
1. Zero Cranelift / zero LLVM in `tpde-aarch64` and `datafusion-tpde-jit`.
2. `cargo test --workspace` + `PROPTEST_CASES=2048 cargo test -p datafusion-tpde-jit --test fuzz` MUST pass 100% (including `-0.0`, `+NaN`, `-NaN`, `0%..99%` NULLs, unaligned slice offsets, `Spill48`, and `1T`/`8T` DataFusion SQL parity).
3. `cargo clippy --workspace --all-targets -- -D warnings` MUST pass with 0 warnings.
4. Keep Suite 3 (`Branchless CSEL` and `NeonSimd`) **100% branchless** so the 50% selectivity curve stays completely flat (no data-dependent branches added to `Branchless` or `NeonSimd`!).

---

## Optimization 1 — Fast 1–5 Instruction `f64` Comparisons (Eliminate 15-Insn `order_key` + `FMOV` Stalls!)

### Problem in v1 (`crates/tpde-aarch64/src/codegen.rs:1109-1161`)
- Scalar `Branchless`/`Branchy` `f64` comparisons emit **15 instructions + 2 cross-domain `FMOV` FP→INT stalls** per comparison (`l_discount >= 0.05`, `l_quantity < 24.0`).
- `NeonSimd` `f64` ordering emits **12 NEON instructions** (`vector_float_order`) per comparison.

### Exact Fix (100% Bit-Exact with Arrow `total_cmp`, Including `-0.0`, `+NaN`, and `-NaN`!)
Detect when a float comparison compares a value against a **known finite non-NaN constant** (check `Op::Constant(Some(bits))` where `!f64::from_bits(bits).is_nan()`; if the constant is on the LHS, swap operands and flip the comparison operator!).

1. **Equality (`Eq`, `Ne`) against finite constant `b`**:
   - Scalar: `FCMP da, db; CSETM xd, Eq/Ne` (**2 instructions, 0 cross-domain `FMOV`!**). Both `+NaN` and `-NaN` are unequal to finite `b`, and `-0.0 == +0.0` is true — 100% exact!
   - NEON: `FCMEQ vd.2d, va.2d, vb.2d` (+ `MVN` for `Ne`) (**1–2 instructions!**). 100% exact!
2. **Ordering (`Lt`, `Le`, `Gt`, `Ge`) against finite constant `b`**:
   - **Scalar**: Emit `FCMP da, db`, followed by `CSETM xd, cond` (`Mi` for `<`, `Ls` for `<=`, `Gt` for `>`, `Ge` for `>=`), followed by a predicted-taken `B.VC done` (`Cond::Vc` = not unordered; **100.0% predicted taken** on non-NaN data, 0 stalls!). Only in the cold 3-instruction NaN fixup block: `FMOV x4, da; ASR x4, x4, #63` (`-1` if `-NaN`, `0` if `+NaN`), setting `xd = x4` for `Lt/Le` and `xd = ~x4` for `Gt/Ge`.
     - Result: **3 instructions on the hot path, 0 `FMOV` stalls, 100% exact even on `-NaN` and `+NaN`!**
   - **NEON** (100% branchless, 5 instructions instead of 12!):
     - Compute `v_d = FCMGT(vb, va)` (for `<`) / `FCMGE(vb, va)` (for `<=`) / `FCMGT(va, vb)` (for `>`) / `FCMGE(va, vb)` (for `>=`).
     - Compute `v30 = FCMEQ(va, va)` (all-1s if not NaN, 0 if NaN).
     - Compute `v31 = SSHR(va, #63)` (all-1s if sign bit 1, 0 if sign bit 0).
     - For `<` / `<=`: `BIC v31, v31, v30` (all-1s iff `-NaN`) → `ORR v_d, v_d, v31`.
     - For `>` / `>=`: `ORN v31, v30, v31` (or `MVN` then `BIC`, i.e., `~(v30 | v31)` = all-1s iff `+NaN`) → `ORR v_d, v_d, v31`.
     - Result: **5 pure-NEON instructions** (down from 12!), 100% branchless, 100% exact for `-0.0`, `+NaN`, and `-NaN`!
3. **General `f64` vs `f64` (neither side is a finite constant)**:
   - Keep the existing exact `total_cmp` fallback (or scalar `FCMP` + `B.VC` cold fallback).

---

## Optimization 2 — Loop-Invariant Code Motion (LICM): Hoist Constants, Base Pointers & Table Pointer!

### Problem in v1 (`codegen.rs:830-835, 1006-1017, 1047-1066, 1189, 1441, 1478`)
- Every `Op::Constant` is re-materialized (`MOVZ+MOVK+MOVK+MOVK+DUP`) on **every row** inside `row_loop`.
- Every `Op::Input` re-loads its base pointer from `Args.inputs[i].values` on **every row**.
- Every output store & aggregate slot access re-loads its base pointer from `Args.outputs` / `Args.state` on **every row**.

### Exact Fix
Before `row_loop` (`head`):
1. **Hoist `table_base` (`Args.state`)** into a dedicated callee-saved GPR (e.g. `x23` in grouped mode, already reserved!) ONCE before the loop instead of `ldr x23, [x0, #24]` on every row!
2. **Hoist active input column base pointers** (for non-null scalar/NEON `I64`/`F64` inputs) into free callee-saved/scratch GPRs before the loop (up to available GPR budget, reserving enough working GPRs so spilling never breaks). Inside `row_loop`, loading column `i` becomes:
   - Scalar: **1 single instruction** `LDR Xd/Dd, [Xbase_i, ROW, LSL #3]`!
   - NEON: `ADD X17, Xbase_i, ROW, LSL #3; LDR Qd, [X17]` (or maintain incrementing byte offset `Xbyte_off = ROW << 3` once per loop iteration!).
   - Wait: maintaining `Xbyte_off` (`+= 16` in NEON / `+= 8` in scalar) or using `LDR Qd, [Xbase_i, Xbyte_off]` (wait: ARM64 has `LDR Qt, [Xn, Xm]` register-offset 128-bit load: `0x3ce06800 | (Xm << 16) | (Xn << 5) | Xt` — **1 SINGLE INSTRUCTION** for 128-bit NEON load AND store!! Let's verify exact encoding with a unit test!).
3. **Hoist output base pointer(s)** (for 1–2 output projections) into GPR(s) before `row_loop`.
4. **Hoist `Op::Constant` nodes** (that fit within a safe register budget, e.g. only when total active non-constant live values + hoisted constants leaves ≥ 6 free working registers in that bank, so `Spill48` stays untouched and never runs out of allocatable registers!).
   - Any hoisted constant is materialized ONCE before `head` and marked pinned/pre-allocated for the entire `row_loop` (skipped inside `row_loop`).

---

## Optimization 3 — 4× Multi-Accumulator Unrolled NEON Loop + Zero-`UMOV` Vector Count (`MemBW-Sum`, `Q6`, `Suite 3`)

### Problem in v1 (`codegen.rs:1348-1392` & `rule.rs` default mode)
1. `JitConfig::default()` defaulted to `CodegenMode::Branchless` (scalar!) instead of `CodegenMode::NeonSimd`, causing `Suite 6 MemBW-Sum` (`Force-On`) to run a single scalar `FADD` chain (`11.90 ms` vs Arrow `1.63 ms`)!
   - Change `CodegenMode::default()` / `JitConfig::default().mode` to `CodegenMode::NeonSimd` (it already falls back cleanly to `Branchless` for `i64` mul/div!).
2. In `vector_global` (`codegen.rs:1376-1379`), every 2-row iteration did TWO `UMOV` FP→GPR stalls just to update `count`!
   - **Fix**: Keep `count` in a NEON vector register (`v_cnt.2d`), initialized to zero before the loop. Inside the loop:
     - Filtered/nullable: `VSUB v_cnt.2d, v_cnt.2d, v_mask.2d` (`0x6ee08400`, **1 instruction, pure NEON domain, 0 `UMOV` stalls!** Since true mask lane is `-1i64`, `0 - (-1) = +1`!).
     - Unconditional (`sel.is_none() && valid.is_none()`): just add `2` (or `8` in 4× unrolled loop) to scalar `count` outside/with `add_imm` — zero `UMOV`!
     - At loop exit: extract `v_cnt.d[0] + v_cnt.d[1]` ONCE and add to `count`!
3. **4× Unrolled Independent NEON Accumulators (8 `f64` rows = 64B cache line per iteration!)** for `vector_global` when `aggregates.len() <= 2` and register pressure allows (e.g. `MemBW-Sum`, `Q6`, `Suite 3`):
   - Maintain 4 independent NEON sum vectors (`v_acc0..v_acc3`) + 1–2 NEON count vectors (if filtered), advancing `ROW` by `8` (`ROW + 8 <= LEN`), running 4 unrolled 2-wide bodies into `v_acc0`, `v_acc1`, `v_acc2`, `v_acc3` (breaking the 3-cycle M5 `FADD` latency dependency chain and saturating all 4 FP pipes + DRAM bandwidth!).
   - After the 8-wide loop, reduce `v_acc0 += v_acc1; v_acc2 += v_acc3; v_acc0 += v_acc2`, then fall through into the existing 2-wide NEON loop + 1-wide scalar tail!
   - **Verify**: `MemBW-Sum` (10M rows) should drop from `11.90 ms` down to **`~1.1–1.8 ms`** (competitive with Arrow SIMD!), and `Q6 (1T)` should drop from `14.9 ms` down to **`~5–7 ms`**!

---

## Optimization 4 — TPC-H Q1 Fast Path: Kill 20M Pre-Scan, Pure-FP `DUP` Lane Extract, Compact Single-Cache-Line Group Slot!

### Problem in v1
1. `codegen.rs:296-310`: Before EVERY Q1 batch, Rust ran `v.iter().all(|&key| (key as u64) < 4)` over both `l_returnflag` and `l_linestatus` (**20M redundant `i64` loads = 160 MB wasted!**).
2. `codegen.rs:1323-1327`: In `NeonSimd` grouped aggregate, lane extraction did `UMOV x16, v.d[lane]; FMOV d31, x16` (2 cross-domain stalls × 5 aggs × 2 lanes = 20 stalls per 2 rows!).
3. `codegen.rs:1449-1456, 1311-1342`: `direct_slot` rewrote 4 header words every row and loaded/stored 5 separate identical `count`s (24 L1 memory ops per row, 128B per group!).

### Exact Fix
1. **Eliminate the Rust `compact` pre-scan completely!**
   - Remove the `v.iter().all(...)` loop in `CompiledKernel::aggregate` (`codegen.rs:296-310`).
   - Instead, inside the JIT `group_slot` / direct fast path: compute `key0 | key1`, compare `< 4` (2 instructions, predicted 100% taken when compact!), and directly index the `0..16` L1 direct table! Only if `(key0 | key1) >= 4` does it branch to the cold hash probe fallback!
   - Even better: when `direct` slot is already initialized (`slot[0] != 0`, predicted 99.9999% taken after first 4 rows!), **skip storing `key0`, `key1`, `valid`!**
2. **Pure-FP `DUP` lane extraction in `NeonSimd` grouped aggregate**:
   - When `bank == Bank::D`:
     - For `lane == 0`: **0 instructions!** `v` as a `D` register already holds lane 0!
     - For `lane == 1`: emit ARM64 scalar **`DUP d31, v.d[1]`** (`0x5e180400 | (v << 5) | 31`) — **1 instruction, pure FP domain, ZERO cross-domain stalls!**
3. **Shared Group `count` for Non-Null Grouped Aggregates**:
   - When `!input_nulls` and all aggregate inputs are statically non-nullable (`!analysis.nullable[agg.value]`), every aggregate in a group has the **EXACT SAME count**!
   - Store ONE shared `count` at `slot[0]` (serving as BOTH `occupied != 0` AND `count`!), followed by keys (`slot[1..1+keys]`), followed by ONLY the value words (`slot[1+keys + i]` for each `Sum`/`Min`/`Max`/`Avg`, skipping `Count` since `Count` reads `slot[0]`!).
   - Check TPC-H Q1 slot size: `1 (count) + 2 (keys) + 4 (sums) = 7 u64s → stride = 8 u64s = 64 bytes` (**1 SINGLE 64B cache line per group** instead of 128B!), and per-row memory traffic drops from **24 ops/row** to **10 ops/row** (1 count load/store + 4 sum loads/stores)!
   - For nullable aggregate inputs, keep the existing general per-aggregate `(count, value)` layout so 100% NULL semantics stay exact!

---

## Optimization 5 — Zero-`memset` Output Buffers + Stack-Allocated `RawInput`s (`Suite 2 D=1..2` & `Suite 1`)

### Problem in v1
- `codegen.rs:235`: `vec![0; len]` zero-fills every output `Vec<u64>` before JIT overwrites every element (doubling DRAM write bandwidth on `D=1..2`!).
- `exec.rs:98-124` and `codegen.rs:351`: Per-batch heap `Vec` allocations showed up as #2 hotspot (`malloc_tiny`/`free`) in `sample`.

### Exact Fix
1. In `CompiledKernel::project`: allocate `let mut v = Vec::<u64>::with_capacity(len);` (do NOT zero-fill!), pass `v.as_mut_ptr()`, run the JIT kernel which returns `out_len <= len` (having initialized `v[0..out_len]`), and call `unsafe { v.set_len(out_len); }`.
   - Safety check: assert `out_len <= len` before `set_len`! Only the validity bitmap (`len.div_ceil(8)`, 64× smaller) remains zero-initialized when nullable.
2. In `CompiledKernel::call` and `Kernels::apply`: use stack-allocated fixed arrays (`[RawInput; 16]`, `[Input; 16]`) when `inputs.len() <= 16`, falling back to `Vec` only for > 16 inputs. Zero per-batch heap allocations on hot paths!

---

## Optimization 6 — Compact 32B Hash Slots + Specialized 1-Key Non-Null Hash Probe + Right-Sized `AggregateTable` (`100K-Group 8T` & `1M-Group`)

### Problem in v1 (`codegen.rs:489-534, 1459-1533`)
1. `100K-Group` (1 non-null `i64` key + 1 `SUM` + 1 `COUNT`) used `stride = 8 u64s = 64B` per slot, and `reserve(len)` pessimistically bloated capacity to `262,144` slots × 64B = `16 MB/partition` (`128 MB` across 8 cores!).
2. `group_slot` hashed `key1 = 0` and `valid = 1` with 2 multiplies and did 3 key loads + 3 compares + 3 branches on every probe!

### Exact Fix
1. **32B Compact Slot Layout** (automatically unlocked by Optimization 4's shared-count layout!):
   - For `100K-Group` (`1 key`, `1 SUM`, `1 COUNT`, non-null): `slot = [count(8), key0(8), sum0(8), pad(8)]` → **`stride = 4 u64s = 32 bytes`** (**2× smaller cache footprint**!).
   - For `1M-Group` (`1 key`, `1 SUM`, non-null): `slot = [count(8), key0(8), sum0(8), pad(8)]` → **`stride = 4 u64s = 32 bytes`**!
2. **Specialized 1-Key Non-Null Hash Probe in `group_slot`**:
   - Compute hash with **1 single 64-bit multiply**: `(key0 * HASH_MULTIPLIER) >> shift`.
   - Compare ONLY `slot[1] == key0` (**1 load + 1 compare + 1 branch** instead of 3!).
   - Keep `table_base` hoisted in `x23` before `row_loop` (Optimization 2!).
3. **Inline Resize Check / Smarter `AggregateTable` Growth**:
   - Instead of pessimistically resizing to `hash_count + batch_len` before every batch (which doubles 100K groups from 131K to 262K on batch 2!), pass `max_inserts = (capacity * 75 / 100).saturating_sub(hash_count)` into `Args` (or check `hash_count >= threshold` ONLY inside the `insert` cold path!).
   - If the `insert` path hits `max_inserts`, immediately return the current `ROW` index (with a high-bit flag or via an output field in `Args`!) so Rust doubles the table and resumes from that exact `ROW`!
   - Result: `100K-Group` stays at **`131,072` slots × 32B = `4.0 MB/partition`** (vs `16 MB/partition` in v1 — **4× smaller L2/SLC footprint across 8 cores!!**) and NEVER over-allocates!

---

## Verification & Benchmark Checklist

1. Run `cargo test --workspace` (all unit + SQL `1T`/`8T` parity tests pass).
2. Run `PROPTEST_CASES=2048 cargo test -p datafusion-tpde-jit --test fuzz` (2,048 random expression trees across `Branchy`, `Branchless`, `NeonSimd` pass 100%).
3. Run `cargo clippy --workspace --all-targets -- -D warnings` (0 warnings).
4. Verify `cargo build --release --workspace` compiles cleanly with `RUSTFLAGS="-C target-cpu=native"`.
5. Note on `Suite 6 MemBW-Sum`: Keep `TPDE-JIT (Cost-Guarded)` bypassing JIT on trivial `SUM(a)`, while `TPDE-JIT (Force-On)` now runs with the default `NeonSimd` 4×-unrolled kernel — let's honestly see if `Force-On` now matches or beats DataFusion Native!

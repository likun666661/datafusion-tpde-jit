# `datafusion-tpde-jit` 深度评测报告（Apple M5 ARM64）

> **纯 Rust 复刻 TUM TPDE（PLDI'25）单遍 SSA → AArch64 `MAP_JIT` 编译器，直连 Apache DataFusion 56.0 的 `PhysicalOptimizerRule` 算子融合引擎**

- **测试平台**：Apple M5（`arm64`，10 核 = 4P + 6E），32 GiB RAM，macOS 26.5.1，`rustc 1.100.1`（`RUSTFLAGS="-C target-cpu=native" --release`）
- **基线版本**：Apache DataFusion `56.0.0` + Arrow `60.2.0`、`Cranelift JIT`（`cranelift-jit 0.139.0-rc.1`，仅用于 `jit-bench` 对比，核心 crate 零 Cranelift/零 LLVM 依赖）、`Rust AOT (-O3 -C target-cpu=native)`、`DuckDB 2.0.1`
- **正确性保障**：`cargo test --workspace` 全绿（含 **2,048 轮 `proptest` 随机表达式模糊测试**），所有 6 套评测在记录耗时前均对 DataFusion 56.0 Native（及 DuckDB 2.0.1）做逐行/逐分组精确校验（`verified = true` / `exact_match = true`）。

---

## 1. 架构总览：零 LLVM / 零 C++ 的单遍编译流水线

核心架构分为两层纯 Rust crate：

1. **`tpde-aarch64`**：严格遵循 PLDI'25 TPDE 单遍编译哲学：
   - **Pass 1（SSA IR 规整）**：紧凑类型化 SSA IR（`I64`/`F64`/`Bool` + SQL 3 值逻辑 + Arrow 任意 bit-offset 空值位图），常量折叠与 CSE-lite；
   - **Pass 2（单遍 Liveness + Last-Use）**：逆序 $O(|V|+|E|)$ 计算每个 SSA 值的最后使用点与寄存器压力；
   - **Pass 3（合并指令选择 + 单遍寄存器分配 + 原生编码）**：直接管理 ARM64 GPR（`x9–x15`, `x19–x28`，严格避开 macOS 保留寄存器 `x18`）与 FPR/NEON（`d0–d7`, `d8–d15`, `d16–d29`），超压时按 Belady 最远下次使用启发式自动溢出到 16 字节对齐栈槽，并直接编码 32-bit AArch64 机器码写入 Apple Silicon `MAP_JIT` 页（RAII `pthread_jit_write_protect_np(0/1)` + `sys_icache_invalidate`）。
   - 支持三种代码生成模式：**`Branchy`**（标量分支）、**`Branchless CSEL`**（全谓词无分支 `CSEL`/`FCSEL`）、**`NeonSimd`**（128-bit 2×64b NEON 向量化 `fadd.2d`/`fmul.2d`/`fmla.2d`/`fcmgt.2d`/`bsl.16b` + 标量尾部）。
2. **`datafusion-tpde-jit`**：通过自定义 **`PhysicalOptimizerRule`（`JitFusionRule`）** 将 DataFusion 56.0 物理计划改写为：
   - **`JitProjectionExec`**：复杂表达式树零中间列物化求值；
   - **`JitFilterProjectExec`**：`Filter + Projection` 单循环融合；
   - **`JitFusedFilterAggExec`**：Umbra/LingoDB 风格 `Filter + Projection + Aggregate` 单循环融合（支持寄存器全局聚合、L1 直索引低基数分组聚合、以及内联 Fibonacci 哈希 + 线性探测开放寻址高基数聚合），无缝挂接 DataFusion `Partial -> FinalPartitioned` 多核归并框架。

---

## 2. 六套残酷评测全景数据

### Suite 1：编译延迟盈亏平衡悬崖（`docs/suite1_breakeven.csv`）

测试表达式：`(a * b + c - d) * 0.5 + (a - c) * (b + 1.5)`（8 个 IR op）。

| 行数 | DataFusion Native | TPDE-JIT (`Branchless`) 冷 / 热 | TPDE-JIT (`NeonSimd`) 冷 / 热 | Cranelift-JIT 冷 / 热 | Rust AOT (`-O3`) |
|---:|---:|---:|---:|---:|---:|
| **1,000** | `2.00 µs` | `8.96 µs` (`5.88 µs` 编译) / `1.42 µs` | `7.46 µs` (`5.08 µs` 编译) / **`0.96 µs`** | `81.79 µs` (`75.75 µs` 编译) / `1.29 µs` | `1.13 µs` |
| **10,000** | `35.38 µs` | `18.38 µs` (**1.93×**) / `23.33 µs` | **`12.75 µs` (2.77× 冷!)** / **`6.21 µs` (5.70×)** | `83.00 µs` (`0.43×` 冷) / `9.58 µs` | `11.17 µs` |
| **100,000** | `156.50 µs` | `232.96 µs` / `106.67 µs` | **`65.88 µs` (2.38× 冷)** / **`59.08 µs` (2.65×)** | `167.92 µs` (`0.93×` 冷) / `93.21 µs` | `116.08 µs` |
| **1,000,000** | `1,904 µs` | `1,148 µs` (`1.66×`) / `1,218 µs` | **`619 µs` (3.07× 冷)** / **`600 µs` (3.17×)** | `1,027 µs` (`1.85×`) / `950 µs` | `1,073 µs` |
| **10,000,000** | `16.99 ms` | `10.41 ms` (`1.63×`) / `10.49 ms` | **`5.93 ms` (2.87× 冷)** / **`5.68 ms` (2.99×)** | `9.13 ms` (`1.86×`) / `9.08 ms` | `10.70 ms` |

- **关键结论**：`TPDE-JIT (NeonSimd)` 纯编译延迟仅 **`5.1–18.2 µs`**（生成 `328 B` 原生 NEON 机器码），比 `Cranelift-JIT`（`68–198 µs`）快 **11×–14×**。因此仅在 **10,000 行**时，`TPDE-JIT` 即使连同冷编译时间也已经反超 DataFusion Native **2.77×**，而此时 Cranelift 仍处于编译回本线以下（`0.43×`）。

---

### Suite 2：表达式深度与寄存器溢出墙（`docs/suite2_depth_spill.csv`）

在 `4,000,000` 行上测试深度 `D = 1..32` 与显式 **`Spill48`（95 ops、48 路并发活跃变量、强制 20 个物理栈溢出槽）**。

| Batch | Depth | DataFusion Native | TPDE (`Branchless`) | TPDE (`NeonSimd`) | Cranelift-JIT | Rust AOT (`-O3`) |
|---:|---|---:|---:|---:|---:|---:|
| `8,192` | `D=1` | `0.533 ms` | `2.214 ms` (`0.24×`) | `1.354 ms` (`0.39×`) | `2.242 ms` (`0.24×`) | `0.491 ms` (`1.09×`) |
| `8,192` | `D=4` | `3.545 ms` | `2.880 ms` (`1.23×`) | **`1.646 ms` (2.15×)** | `2.854 ms` (`1.24×`) | `0.852 ms` (`4.16×`) |
| `8,192` | `D=8` | `7.189 ms` | `2.978 ms` (`2.41×`) | **`1.724 ms` (4.17×)** | `2.823 ms` (`2.55×`) | `1.049 ms` (`6.85×`) |
| `8,192` | `D=16` | `13.870 ms` | `4.192 ms` (`3.31×`) | **`2.448 ms` (5.67×)** | `4.211 ms` (`3.29×`) | `1.997 ms` (`6.95×`) |
| `8,192` | `D=32` | `28.058 ms` | `9.517 ms` (`2.95×`) | **`5.482 ms` (5.12×)** | `9.302 ms` (`3.02×`) | `35.123 ms` (`0.80×`*) |
| `8,192` | `Spill48` (20 spills) | `73.276 ms` | `33.866 ms` (`2.16×`) | **`22.688 ms` (3.23×)** | `32.433 ms` (`2.26×`) | `14.195 ms` (`5.16×`) |
| `65,536` | `D=16` | `12.514 ms` | `4.070 ms` (`3.07×`) | **`2.304 ms` (5.43×)** | `4.098 ms` (`3.05×`) | `1.985 ms` (`6.30×`) |
| `65,536` | `Spill48` (20 spills) | `61.241 ms` | `33.604 ms` (`1.82×`) | **`22.182 ms` (2.76×)** | `32.404 ms` (`1.89×`) | `14.295 ms` (`4.28×`) |

> \* 注：`Rust AOT` 在 `D=32` 处跌落是因为 `for j in 0..32` 超过 LLVM 默认循环展开阈值，内层保留了 `j % 2 == 0` 运行时分支；而 `TPDE-JIT` 与 `Cranelift` 从 DAG 直接发射直线展开指令。在 `Spill48` 下，`TPDE-JIT (NeonSimd)` 仅用 **`17.8 µs`** 完成含 20 个栈槽溢出的单遍分配（比 Cranelift `165.6 µs` 快 **9.3×**），执行仍反超 DataFusion Native **3.23×**、快于 Cranelift **43%**。

![Suite 1 & Suite 2](figures/fig1_compile_breakeven_and_depth.png)

---

### Suite 3：选择率与分支预测惩罚山峰（`docs/suite3_selectivity.csv`）

`10,000,000` 行均匀随机分布：`SELECT SUM(a * b + c) WHERE p1 > thresh AND p2 < 0.8`。

| 选择率 | DataFusion Native | TPDE (`Branchy`) | TPDE (`Branchless CSEL`) | TPDE (`NeonSimd`) | Cranelift-JIT | Rust AOT (`-O3`) |
|---:|---:|---:|---:|---:|---:|---:|
| `0.1%` | `9.01 ms` | `16.27 ms` | `17.73 ms` | `10.30 ms` (`0.87×`) | `11.38 ms` | `9.02 ms` |
| `10%` | `13.98 ms` | `23.83 ms` | `17.10 ms` | **`10.05 ms` (1.39×)** | `19.21 ms` | `13.89 ms` |
| `25%` | `15.99 ms` | `36.40 ms` | `17.08 ms` | **`10.02 ms` (1.60×)** | `30.90 ms` | `28.15 ms` |
| **`50%`** | `20.10 ms` | **`57.30 ms` (崖崩)** | **`16.96 ms` (1.18×)** | **`9.89 ms` (2.03× / 1.01B rows/s)** | `50.77 ms` | `38.86 ms` |
| `75%` | `22.12 ms` | `38.73 ms` | `17.04 ms` (`1.30×`) | **`9.97 ms` (2.22×)** | `31.19 ms` | `25.61 ms` |
| `90%` | `31.08 ms` | `26.44 ms` | `17.06 ms` (`1.82×`) | **`10.07 ms` (3.09×)** | `19.51 ms` | `18.36 ms` |
| `99%` | `19.21 ms` | `18.23 ms` | `16.82 ms` (`1.14×`) | **`10.16 ms` (1.89×)** | `11.94 ms` | `13.65 ms` |

- **教科书级现象**：所有带数据相关分支的实现（`TPDE Branchy` `57.30 ms`、`Cranelift` `50.77 ms`、`Rust AOT` `38.86 ms`）都在 50% 随机选择率处撞出巨大的分支预测失败山峰；而 **`TPDE Branchless CSEL` 全程拉平在 `17.0 ms`**，**`TPDE NeonSimd` 全程拉平在 `9.9 ms`（10.1 亿行/秒）**，在 50% 处比 `Branchy` 快 **5.79×**、比 DataFusion Native 快 **2.03×**（90% 处快 **3.09×**）！

---

### Suite 4：脏 SQL 拷打（`docs/suite4_null_torture.csv`）

复杂表达式：`CASE WHEN (flag_a > 0 AND flag_b < 50) OR flag_c IS NULL THEN (a * b + c) / NULLIF(d, 0.0) ELSE (a - b) * 0.25 END`，覆盖 0%–99% NULL、非字节对齐 slice offset（`0, 3, 7, 13`）、除零保护、`NaN` 与 SQL 3 值逻辑。

- **20/20 组合 `exact_match = true`**（零语义偏差）。
- **`0%` NULL（offset=7）**：`TPDE CSEL` `20.71 ms`（`483 M rows/s`）vs DataFusion Native `85.37 ms`（**4.12×**），快于带分支的 `Rust AOT`（`56.02 ms`）2.7×。
- **`1% / 10% / 50%` NULL（offset=7）**：`TPDE CSEL` 稳定维持 **`40.7–41.8 ms`（239–246 M rows/s）**，持续领先 DataFusion Native（`102–104 ms`）**2.47×–2.55×**；在 `50%` NULL 下领先分支型 `Rust AOT`（`128 ms`）**3.15×**。
- **`99%` NULL（诚实短板）**：当 99% 行为 NULL 时，DataFusion Native（`35.0 ms`）与 `Rust AOT`（`24.2 ms`）依靠极高可预测性的短路分支直接跳过除法；无分支 `TPDE CSEL`（`41.4 ms`，`0.85×`）依然逐行执行算术指令，因此略慢于短路分支。

![Suite 3 & Suite 4](figures/fig2_selectivity_and_null_torture.png)

---

### Suite 5：端到端真 SQL 流水线融合 — TPC-H Q6 / Q1 / 100K-Group + DuckDB 2.0.1（`docs/suite5_pipeline_tpch.csv` & `docs/suite5_duckdb.csv`）

在完全相同的 `10,000,000` 行 TPC-H `lineitem` 内存表上，测试真实 DataFusion 56.0 SQL（`SessionContext` + `JitFusionRule`，包含 `Partial -> FinalPartitioned` 多核归并）与 **DuckDB 2.0.1**（`1T` 与 `8T`，结果与 DataFusion 逐行精确对齐）。

| Query | 线程 | DataFusion Native | DataFusion + TPDE (`Branchless`) | DataFusion + TPDE (`NeonSimd`) | Cranelift-JIT | Rust AOT (`-O3`) | DuckDB 2.0.1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **TPC-H Q6** | `1T` | `15.65 ms` | `24.55 ms` (`0.64×`) | **`14.90 ms` (1.05×)** | `14.99 ms` (`1.04×`) | `16.67 ms` (`0.94×`) | `17.06 ms` (`0.92×`) |
| **TPC-H Q6** | `8T` | `4.62 ms` | `6.52 ms` (`0.71×`) | **`4.12 ms` (1.12×)** | `3.89 ms` (`1.19×`) | `4.35 ms` (`1.06×`) | `4.46 ms` (`1.04×`) |
| **TPC-H Q1** | `1T` | `120.02 ms` | **`36.71 ms` (3.27×)** | `38.66 ms` (`3.10×`) | `31.42 ms` (`3.82×`) | `29.25 ms` (`4.10×`) | `63.68 ms` (`1.88×`) |
| **TPC-H Q1** | `8T` | `28.59 ms` | `11.13 ms` (`2.57×`) | **`10.36 ms` (2.76×)** | `8.65 ms` (`3.31×`) | `7.75 ms` (`3.69×`) | `13.44 ms` (`2.13×`) |
| **100K-Group** | `1T` | `57.63 ms` | `45.39 ms` (`1.27×`) | **`42.57 ms` (1.35×)** | `47.74 ms` (`1.21×`) | `229.24 ms`* (`0.25×`) | `86.56 ms` (`0.67×`) |
| **100K-Group** | `8T` | **`27.84 ms`** | `37.54 ms` (`0.74×`) | `36.61 ms` (`0.76×`) | `59.86 ms` (`0.47×`) | `90.49 ms`* (`0.31×`) | `46.57 ms` (`0.60×`) |

> \* 注：Rust AOT 在高基数分组上使用标准库 `std::collections::HashMap`（SipHash-1-3），而 `TPDE-JIT` 在机器码内直接发射 Fibonacci 乘法哈希 + 线性探测开放寻址表。所有 `TPDE-JIT` 流水线编译耗时仅 **`26–46 µs`**（Cranelift 为 `120–165 µs`）。
> - **最震撼亮点**：在完整 DataFusion SQL 端到端链路中，挂上 `JitFusionRule` 后，**TPC-H Q1 单核直接提速 `3.27×`（`120.0 ms -> 36.7 ms`），反超 DuckDB 2.0.1（`63.7 ms`）达 `1.73×`**；**8 核提速 `2.76×`（`28.6 ms -> 10.4 ms`），反超 DuckDB 2.0.1（`13.4 ms`）达 `1.30×`**！TPC-H Q6 1T/8T 同样双杀 DataFusion Native 与 DuckDB 2.0.1。
> - **诚实观察（100K-Group 8T）**：单核下 `TPDE-JIT` 以 `42.6 ms` 击败 DataFusion Native（`57.6 ms`）与 DuckDB（`86.6 ms`）；但在 8 核下，8 个分区各自维护 100K 槽位局部哈希表并在 DataFusion `FinalPartitioned` 阶段合并，带来额外合并开销（`36.6 ms` vs DataFusion Native `27.8 ms`），但仍快于 DuckDB 2.0.1（`46.6 ms`）和 Cranelift（`59.9 ms`）。

---

### Suite 6：诚实反例与代价模型校准（`docs/suite6_adversarial.csv`）

专门测试 JIT **应该输** 的三大场景，验证 `JitFusionRule` 代价模型能否自动止损：

| 反例负载 | DataFusion Native | TPDE (`Force-On`) | TPDE (`Cost-Guarded`) | Cranelift-JIT | 结论 |
|---|---:|---:|---:|---:|---|
| **`MemBW-Sum`** (`SUM(a)` 10M 行) | **`1.63 ms`** | `11.90 ms` (`0.14×` 惨败) | **`1.64 ms` (`0.99×`, 未触发 JIT)** | `5.71 ms` (`0.28×`) | 纯带宽受限单列聚合应由 Arrow 多累加器 SIMD 执行；代价守卫自动旁路，零回退！ |
| **`Tiny-500-Cold`** (500 行冷查) | `0.157 ms` | `0.167 ms` (`0.94×`, 编译 `5.9 µs`) | `0.171 ms` (`0.92×`, 未触发 JIT) | `0.062 ms` (无 SQL 计划) | 行数低于阈值时不应浪费编译开销（`min_rows_threshold` 自动跳过编译）。 |
| **`LLC-Thrash-1M-Groups`** (100 万随机分组) | `172.55 ms` | **`117.21 ms` (1.47×)** | `166.28 ms` (`1.04×`, 未触发 JIT) | `181.88 ms` (`0.95×`) | 意外收获：内联开放寻址表避开了 DataFusion Row 格式装箱，即使在 LLC 抖动下仍快 1.47×！ |

![Suite 5 & Suite 6](figures/fig3_tpch_pipeline_and_adversarial.png)

---

## 3. 代价模型校准建议（生产级 `JitConfig` 默认值）

基于 6 套实测数据，给 DataFusion 56.0 接入 `JitFusionRule` 的黄金默认配置：

1. **`mode = CodegenMode::NeonSimd`**（回退 `Branchless`）：在几乎所有 `f64` 表达式、中等选择率过滤与 TPC-H 流水线上全面碾压 `Branchy`，彻底消灭 50% 分支预测失败山峰；
2. **`min_expr_ops = 3`**：Suite 2 证明 `D=1..2` 时 Arrow SIMD 已贴近 DRAM 带宽，`D >= 4` 才进入 `2×–5.7×` 黄金加速带；
3. **`min_rows_threshold = 4_096`**：Suite 1 证明 `TPDE-JIT` 编译仅需 `5–18 µs`，`10K` 行即实现冷启动 `2.77×` 正收益，`4K` 行是极安全的冷启动保本阈值；
4. **`enable_filter_agg_fusion = true`**（仅当存在 Filter 或非平凡算术投影，跳过纯 `SUM(col)`）：保住 TPC-H Q1 `3.27×` / Q6 `1.12×` 融合红利，同时在 `MemBW-Sum` 上 0% 性能退化。

# `datafusion-freejoin-cbo` 深度评测报告（Apple M5 ARM64）

> **纯 Rust SIGMOD'23 Free Join（WCOJ + COLT 懒构建 Trie）+ SIGMOD'06 Moerkotte DPccp 连接重排 + 64B BlockedBloom SIP 半连接下推，原生集成至 Apache DataFusion 56.0**

- **测试平台**：Apple M5（`arm64`，10 核），32 GiB RAM，macOS 26.5.1，`RUSTFLAGS="-C target-cpu=native" --release`
- **对比基线**：Apache DataFusion `56.0.0` Native、**DuckDB `2.0.1`**、教学版 `Textbook-Eager-WCOJ`（全量预排序 Trie）、`Naive-LeftDeep`、以及故意注入 `100×` 基数估错的 `DPccp-Misest-100x`
- **正确性保障**：`cargo test --workspace`（40/40 全绿，含 DPccp 穷举等价性、BlockedBloom 零假阴性 `proptest`、多核环状/混合连接与 `JitFusionRule` 协同组合测试），全部 4 套评测（J1–J4）均通过 DataFusion 56.0 与 DuckDB 2.0.1 逐结果精确校验（`verified = true`），Trie 与过滤器构建耗时全部计入执行时间。

---

## 1. Suite J1 · 环状多表连接屠宰场（[suite_j1_cyclic.csv](suite_j1_cyclic.csv)）

在带高度数 Hub 节点的倾斜有向图上跑 4 类经典环状查询（8 核中位数 `ms`，括号内为中间连接物化行数）：

| 环状查询 | `DataFusion-56` (中间行) | `DuckDB 2.0.1` | `Textbook-Eager-WCOJ` | **`FreeJoin-COLT (WCOJ)`** | **相对 DF / DuckDB 加速** |
|---|---:|---:|---:|---:|---|
| **`Triangle`** (`1T` / `8T`) | `542.1` / `484.1 ms` (`24.86M`) | `2.07` / **`1.71 ms`** | `15.47` / `7.13 ms` (`0`) | `4.70` / **`1.92 ms`** (`0`) | **`252.6×` vs DF** · `3.72×` vs Eager |
| **`4-Cycle`** (`1T` / `8T`) | `162.2` / `88.9 ms` (`25.10M`) | `3.34` / `3.14 ms` | `25.23` / `8.90 ms` (`0`) | `12.02` / **`2.91 ms`** (`0`) | **`30.5×` vs DF** · **反超 DuckDB!** |
| **`4-Clique`** (6 表全连接, `1T`/`8T`) | `577.4` / `549.4 ms` (`24.86M`) | `253.4` / **`302.0 ms`** | `29.18` / `17.98 ms` (`0`) | `9.25` / **`3.58 ms`** (`0`) | **`153.5×` vs DF · `84.4×` 碾压 DuckDB!** |
| **`Bowtie`** (5 表双三角, `1T`/`8T`) | `665.7` / `509.1 ms` (`25.09M`) | `4.64` / `3.70 ms` | `28.95` / `10.54 ms` (`0`) | `11.47` / **`3.56 ms`** (`0`) | **`143.0×` vs DF** · **反超 DuckDB!** |

- **深层架构洞察**：为什么 DuckDB 2.0.1 在 `Triangle`/`4-Cycle`/`Bowtie` 上只有 `1.7–3.7 ms`，一到 **`4-Clique` 却直接暴炸到 `302 ms`**？
  - 因为 DuckDB 依靠内置的二进制连接半连接过滤（Bloom Filter Pushdown）能剪掉带死胡同（Sink）的 Hub 路径，但在 **`4-Clique`（6 条边全连通稠密团）**里，任何二进制连接都逃不开 $O(N^{1.5})$ 的 AGM 下界中间爆炸；而我们的 **`FreeJoin-COLT` 严格遵守 AGM Bound 且 0 中间行物化，仅用 `3.58 ms` 直接甩开 DuckDB 2.0.1 达 `84.4×`**，并且凭借 COLT 懒构建 Trie 比教学版全量预排序 `Eager-WCOJ` 快 **`3×–5×`**！

---

## 2. Suite J3 · 环状 + 星型混合查询：`Free Join` 主场（[suite_j3_hybrid.csv](suite_j3_hybrid.csv)）

三角形环状核心 + 2 张带选择性过滤的顶点属性表（`SUM(weight * score)`）：

| 线程 | `DataFusion-56` | `DuckDB 2.0.1` | `Textbook-Eager-WCOJ` | **`FreeJoin-COLT + SIP`** | **领先幅度** |
|---:|---:|---:|---:|---:|---|
| `1T` | `581.56 ms` | `32.35 ms` | `18.09 ms` (`32.1×`) | **`10.60 ms`** | **`54.9×` vs DF · `3.05×` vs DuckDB** |
| `8T` | `489.82 ms` | `23.32 ms` | `8.41 ms` (`58.2×`) | **`3.86 ms`** | **`127.0×` vs DF · `6.05×` vs DuckDB · `2.18×` vs Eager** |

![Suite J1 & Suite J3](figures/fig4_wcoj_cyclic_and_hybrid.png)

---

## 3. Suite J2 · 5 表星型/雪花 CBO + SIP + 100× 估错消融（[suite_j2_cbo_sip.csv](suite_j2_cbo_sip.csv)）

`2,000,000` 行事实表关联 4 张选择性维度表（`customer` / `supplier` / `nation` / `region`）：

| 选手 | `1T` 耗时 | `8T` 耗时 | SIP 过滤率 | 结论 |
|---|---:|---:|---:|---|
| `DPccp-Misest-100x` (故意 100× 基数估错) | `29.14 ms` | `16.70 ms` | `0%` | **比正确 DPccp 慢 `7.03×`！证明基数估计是 CBO 的命门** |
| `Naive-LeftDeep-NoCBO` (未重排左深树) | `18.70 ms` | `5.68 ms` | `0%` | 未重排直接多做 2.4× 无效连接 |
| `DataFusion-56-Native` | `14.01 ms` | `3.94 ms` | `0%` | 原生计划 |
| **`DPccp-CBO-Only`** | **`7.13 ms` (`1.96×`)** | **`2.37 ms` (`1.66×`, #1!)** | `0%` | **8 核 `2.37 ms` 直接反超 DuckDB 2.0.1 (`2.74 ms`)!** |
| `DPccp-CBO + Bloom-SIP` | `15.72 ms` | `4.32 ms` | **`97.92%`** | **诚实工程发现**：纯内存表上过滤出新 Arrow Batch 的拷贝开销超过了直接探测 L1 哈希表（仅在磁盘/Parquet 延迟物化或大哈希表下才赚回拷贝成本） |
| `DuckDB 2.0.1` | `5.86 ms` | `2.74 ms` | — | 强基线 |

---

## 4. Suite J4 · 诚实反例：无环双表连接（[suite_j4_adversarial.csv](suite_j4_adversarial.csv)）

`1,000,000 × 100,000` 行普通无环双表等值连接（50% 匹配率）：
- **`Forced-WCOJ-Trie`**：`1T` **`22.18 ms`（`0.06×`，慢 15.7×！）** / `8T` **`14.29 ms`（`0.16×`）**——强开 Trie 毫无必要且严重退化；
- **`FreeJoin-CBO (Cost-Guarded)`**：自动识别无环双表结构，旁路 WCOJ 走原生哈希连接——`1T` **`1.42 ms`（`1.00×`，快于 DuckDB `2.35 ms`）**，`8T` **`2.21 ms`（`1.04×`）**，**零退化**！

![Suite J2 & Suite J4](figures/fig5_dpccp_cbo_sip_and_adversarial.png)

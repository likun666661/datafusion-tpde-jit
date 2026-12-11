#!/usr/bin/env python3
"""Render the verified benchmark CSVs as three 300-DPI PNG figures."""
import argparse
import csv
from pathlib import Path
from statistics import median

NATIVE = "DataFusion-Native"
BRANCHY = "TPDE-JIT (Branchy)"
BRANCHLESS = "TPDE-JIT (Branchless CSEL)"
NEON = "TPDE-JIT (NeonSimd)"
CLIF = "Cranelift-JIT"
AOT = "Rust-AOT (-O3)"
DUCKDB = "DuckDB 2.0.1"
FORCE = "TPDE-JIT (Force-On)"
GUARD = "TPDE-JIT (Cost-Guarded)"
DF_BRANCHLESS = "DataFusion+TPDE-JIT (Branchless)"
DF_NEON = "DataFusion+TPDE-JIT (NeonSimd)"

COLORS = {
    NATIVE: "#4b5669", BRANCHY: "#bb5838", BRANCHLESS: "#006fa6", NEON: "#007b62",
    CLIF: "#8556a1", AOT: "#926002", DUCKDB: "#b24276",
    FORCE: "#bb5838", GUARD: "#007b62", DF_BRANCHLESS: "#006fa6", DF_NEON: "#007b62",
}
LABELS = {
    NATIVE: "DataFusion", BRANCHY: "TPDE Branchy", BRANCHLESS: "TPDE CSEL",
    NEON: "TPDE NEON", CLIF: "Cranelift", AOT: "Rust AOT", DUCKDB: "DuckDB 2.0.1",
    FORCE: "TPDE forced", GUARD: "TPDE guarded", DF_BRANCHLESS: "DataFusion + TPDE CSEL",
    DF_NEON: "DataFusion + TPDE NEON",
}
STYLE = ("-", "--", "-.", ":")


def load(root, name):
    path = root / f"{name}.csv"
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"No measurements in {path}")
    if any(row.get("verified", "true") != "true" or row.get("exact_match", "true") != "true" for row in rows):
        raise ValueError(f"Unverified measurements in {path}")
    return rows


def series(rows, name, x, y, x_key=float, **where):
    points = [
        (x_key(row[x]), float(row[y]))
        for row in rows
        if row["contender"] == name and all(row[k] == str(v) for k, v in where.items())
    ]
    if not points:
        raise ValueError(f"Missing {name} series for {x} and {y} ({where})")
    return tuple(zip(*sorted(points)))


def panel(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontweight="bold", pad=12)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.35, linewidth=0.6)


def line(ax, xy, name, style="-", label=None, alpha=1):
    ax.plot(*xy, color=COLORS[name], marker="o", markersize=3.8, linewidth=1.65,
            linestyle=style, alpha=alpha, label=label or LABELS[name])


def fig1(plt, root):
    s1 = load(root, "suite1_breakeven")
    s2 = load(root, "suite2_depth_spill")
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.4, 4.8), layout="constrained")
    panel(a, "Cold compile and execution", "Input rows", "Cold latency (µs)")
    a.set(xscale="log", yscale="log")
    for name in (NATIVE, BRANCHLESS, NEON, CLIF, AOT):
        line(a, series(s1, name, "rows", "cold_total_us"), name)
    a.legend(loc="upper left", frameon=False, fontsize=8)
    inset = a.inset_axes([0.58, 0.10, 0.38, 0.36])
    compilers = (BRANCHLESS, NEON, CLIF)
    medians = [median(float(r["compile_us"]) for r in s1 if r["contender"] == name) for name in compilers]
    inset.bar(range(3), medians, color=[COLORS[n] for n in compilers], width=0.65)
    inset.set(yscale="log", xticks=range(3), xticklabels=["CSEL", "NEON", "CLIF"])
    inset.set_title("Median compile (µs)", loc="left", fontsize=8)
    inset.tick_params(labelsize=7, length=2)

    panel(b, "Expression depth and spilling", "Expression depth", "Speedup vs. DataFusion (×)")
    depths = ["1", "2", "4", "8", "16", "32", "Spill48"]
    b.set_xticks(range(len(depths)), depths)
    b.axhline(1, color=COLORS[NATIVE], linewidth=0.9, linestyle=":")
    for name in (BRANCHLESS, NEON, CLIF, AOT):
        for size, sty in ((8192, "-"), (65536, "--")):
            xy = series(s2, name, "depth_label", "speedup_vs_df", depths.index, batch_size=size)
            line(b, xy, name, sty, LABELS[name] if size == 8192 else "_nolegend_")
    b.legend(loc="best", frameon=False, fontsize=8, title="Solid 8K · dashed 64K", title_fontsize=8)
    return fig


def fig2(plt, root):
    s3 = load(root, "suite3_selectivity")
    s4 = load(root, "suite4_null_torture")
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.4, 4.8), layout="constrained")
    panel(a, "Filter selectivity", "Qualifying rows (%)", "Batch execution (ms)")
    for name in (NATIVE, BRANCHY, BRANCHLESS, NEON, CLIF, AOT):
        line(a, series(s3, name, "selectivity_pct", "exec_ms"), name)
    a.axvline(50, color="#bfc6d1", linewidth=0.8, zorder=0)
    a.legend(loc="best", frameon=False, fontsize=8, ncols=2)

    panel(b, "Nullable CASE and division", "Input NULL density (%)", "Throughput (million rows/s)")
    labels = ("0", "1", "10", "50", "99")
    b.set_xticks(range(len(labels)), labels)
    for name in (NATIVE, BRANCHLESS, CLIF, AOT):
        for i, offset in enumerate((0, 3, 7, 13)):
            xy = series(s4, name, "null_pct", "throughput_mrows_s", labels.index, slice_offset=offset)
            line(b, xy, name, STYLE[i], LABELS[name] if i == 0 else "_nolegend_", alpha=1 if i == 0 else 0.65)
    b.legend(loc="best", frameon=False, fontsize=8, title="Offsets 0, 3, 7, 13 by line style", title_fontsize=8)
    return fig


def bars(ax, rows, categories, names, x_key, y_key):
    index = {(x_key(row), row["contender"]): float(row[y_key]) for row in rows}
    width = 0.84 / len(names)
    for i, name in enumerate(names):
        x = [j + (i - (len(names) - 1) / 2) * width for j in range(len(categories))]
        ax.bar(x, [index[k, name] for k in categories], width=width * 0.9,
               color=COLORS[name], label=LABELS[name])


def fig3(plt, root):
    s5 = load(root, "suite5_pipeline_tpch") + load(root, "suite5_duckdb")
    s6 = load(root, "suite6_adversarial")
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.5, 5.0), layout="constrained")
    panel(a, "TPC-H pipelines", "SQL workload and target partitions", "Execution (ms)")
    categories = [(q, t) for q in ("Q6", "Q1", "100K-Group") for t in (1, 8)]
    bars(a, s5, categories, (NATIVE, DF_BRANCHLESS, DF_NEON, CLIF, AOT, DUCKDB),
         lambda row: (row["query"], int(row["threads"])), "exec_ms")
    a.set_xticks(range(len(categories)), [f"{q}\n{t}T" for q, t in categories])
    a.set_yscale("log")
    a.legend(loc="best", frameon=False, fontsize=7.5, ncols=2)

    panel(b, "Adversarial workloads", "SQL workload", "Latency vs. DataFusion (×)")
    workloads = ("MemBW-Sum", "Tiny-500-Cold", "LLC-Thrash-1M-Groups")
    for row in s6:
        row["slowdown"] = 1.0 / float(row["speedup_vs_df"])
    bars(b, s6, workloads, (NATIVE, FORCE, GUARD, CLIF, AOT), lambda row: row["workload"], "slowdown")
    b.set_xticks(range(len(workloads)), ["Memory-bandwidth\nsum", "500 rows\ncold", "1M groups\nhash aggregate"])
    b.set_yscale("log")
    b.axhline(1, color=COLORS[NATIVE], linewidth=0.9, linestyle=":")
    b.legend(loc="best", frameon=False, fontsize=8, ncols=2)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("docs"))
    parser.add_argument("--output", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": "#182334",
        "axes.labelcolor": "#25334a", "axes.edgecolor": "#adb7c6", "axes.spines.top": False,
        "axes.spines.right": False, "grid.color": "#a6b4c6", "xtick.color": "#37465b",
        "ytick.color": "#37465b", "figure.facecolor": "#ffffff", "savefig.dpi": 300,
    })
    args.output.mkdir(parents=True, exist_ok=True)
    for make, filename in (
        (fig1, "fig1_compile_breakeven_and_depth.png"),
        (fig2, "fig2_selectivity_and_null_torture.png"),
        (fig3, "fig3_tpch_pipeline_and_adversarial.png"),
    ):
        fig = make(plt, args.input)
        fig.savefig(args.output / filename, dpi=300, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    main()

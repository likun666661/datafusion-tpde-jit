#!/usr/bin/env python3
"""Render verified J1–J4 CSVs as two 300 dpi figures."""

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

NATIVE = ("DataFusion-56-Native", "DataFusion 56", "#294866")
DUCK = ("DuckDB-2.0.1", "DuckDB 2.0.1", "#E9A230")
EAGER = ("Textbook-Eager-WCOJ", "Eager WCOJ", "#9883B8")
GREEN = "#008579"
INK = "#162D40"
FILES = ["suite_j1_cyclic", "suite_j2_cbo_sip", "suite_j3_hybrid", "suite_j4_adversarial"]


def read(path):
    results = {}
    with path.open(newline="") as stream:
        for record in csv.DictReader(stream):
            key = (record.get("query", record.get("workload")), int(record["threads"]), record["contender"])
            ms = float(record["exec_ms"])
            if record["verified"] != "true" or key in results or not 0 < ms < math.inf:
                raise ValueError(f"Invalid or duplicate measurement in {path} for {key}")
            results[key] = (ms, record.get("intermediate_rows"))
    return results


def panel(ax, title, records, categories, engines, log=False):
    ax.set_title(title, loc="left", pad=17, weight="bold", fontsize=14)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DFE6EB", lw=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#C4CFD6")
    ax.tick_params(length=0, pad=8)
    width = 0.80 / len(engines)
    values = []
    for i, (name, label, color) in enumerate(engines):
        times = [records[q, t, name][0] for q, t in categories]
        values.extend(times)
        x = [j + width * (i - (len(engines) - 1) / 2) for j in range(len(times))]
        ax.bar(x, times, width=width * 0.92, label=label, color=color)
    labels = [f"{t}T" for _, t in categories]
    if log:
        ax.set_yscale("log")
        ax.set_ylim(min(values) / 1.7, max(values) * 1.45)
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5) if max(values) / min(values) < 50 else (1,)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
        ax.tick_params(which="minor", length=0)
        ax.yaxis.set_minor_formatter(NullFormatter())
        labels = []
        for q, t in categories:
            count = int(records[q, t, NATIVE[0]][1])
            size = f"{count / 1e6:.1f}M" if count >= 1e6 else f"{count / 1e3:.1f}k"
            labels.append(f"{q}\n{size} rows")
    else:
        ax.set_ylim(0, max(values) * 1.12)
    ax.set_xticks(range(len(categories)), labels)
    ax.set_ylabel("Execution time (ms, log scale)" if log else "Execution time (ms)", labelpad=9)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.235), ncol=len(engines) // 2,
              columnspacing=1.25, handlelength=1.1, handletextpad=0.55, frameon=False, fontsize=9.5)


def figure(out, filename, left, right, note):
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.7), gridspec_kw={"width_ratios": [1.22, 1]})
    fig.subplots_adjust(left=0.072, right=0.984, bottom=0.345, top=0.885, wspace=0.23)
    panel(axes[0], **left)
    panel(axes[1], **right)
    fig.text(0.072, 0.04, note, color="#486173", fontsize=9.5)
    fig.savefig(out / filename, dpi=300, facecolor="white")
    plt.close(fig)
    print(out / filename)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", "--docs-dir", type=Path, default=Path("docs"))
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    out = args.out_dir or args.input_dir / "figures"
    out.mkdir(exist_ok=True, parents=True)
    j1, j2, j3, j4 = [read(args.input_dir / f"{name}.csv") for name in FILES]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.labelcolor": INK,
                         "axes.titlecolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK})
    figure(
        out, "fig4_wcoj_cyclic_and_hybrid.png",
        dict(title="J1    Cyclic joins at 8T", records=j1, log=True,
             categories=[(q, 8) for q in ["Triangle", "4-Cycle", "4-Clique", "Bowtie"]],
             engines=[NATIVE, DUCK, EAGER, ("FreeJoin-COLT (WCOJ)", "FreeJoin COLT", GREEN)]),
        dict(title="J3    Triangle with filtered dimensions", records=j3,
             categories=[("Hybrid", t) for t in (1, 8)],
             engines=[NATIVE, DUCK, EAGER, ("FreeJoin-COLT + SIP", "FreeJoin COLT + SIP", GREEN)]),
        "J1 row counts sum DataFusion’s intermediate join outputs before the last join. Both trie engines aggregate directly. Lower times are better.",
    )
    figure(
        out, "fig5_dpccp_cbo_sip_and_adversarial.png",
        dict(title="J2    Five-table star and snowflake", records=j2,
             categories=[("Star-Snowflake", t) for t in (1, 8)],
             engines=[("Naive-LeftDeep-NoCBO", "Naive left-deep", "#8397A6"),
                      ("DPccp-Misest-100x", "100× misestimate", "#CC6453"), NATIVE,
                      ("DPccp-CBO-Only", "DPccp", "#5787BF"),
                      ("DPccp-CBO + Bloom-SIP", "DPccp + SIP", GREEN), DUCK]),
        dict(title="J4    Two-table join at 50% match rate", records=j4,
             categories=[("Two-Table", t) for t in (1, 8)],
             engines=[NATIVE, DUCK, ("Forced-WCOJ-Trie", "Forced WCOJ", "#CC6453"),
                      ("FreeJoin-CBO (Cost-Guarded)", "Cost-guarded CBO", GREEN)]),
        "Median execution times exclude planning. The J4 cost guard retains DataFusion’s hash join. Lower times are better.",
    )


if __name__ == "__main__":
    main()

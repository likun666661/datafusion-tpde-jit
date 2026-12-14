#!/usr/bin/env python3
"""Check and time the exact exported SQL on in-memory DuckDB 2.0.1 tables."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import duckdb

VERSION = "2.0.1"
LABEL = f"DuckDB-{VERSION}"


def intermediate_rows(connection, sql):
    profile = json.loads(connection.execute("EXPLAIN (ANALYZE, FORMAT JSON) " + sql).fetchone()[1])

    def visit(node, inside=False):
        join = node["type"].endswith("_JOIN")
        own = node["intermediate_rows"] if join and inside else 0
        return own + sum(visit(child, inside or join) for child in node.get("children", []))

    return sum(visit(node) for node in profile["operator"])


def measure(connection, entry, threads, baseline, samples):
    sql = entry["sql"]
    connection.execute(f"SET threads={threads}")
    start = perf_counter_ns()
    connection.execute("PREPARE bench_query AS " + sql)
    plan_us = (perf_counter_ns() - start) / 1000
    elapsed = []
    expected = [tuple(entry["expected"])]
    for i in range(samples + 1):
        start = perf_counter_ns()
        actual = connection.execute("EXECUTE bench_query").fetchall()
        ms = (perf_counter_ns() - start) / 1e6
        if actual != expected:
            raise ValueError(f"{entry['query']} {threads}T expected {expected}, got {actual}")
        if i:
            elapsed.append(ms)
    connection.execute("DEALLOCATE bench_query")
    ms = median(elapsed)
    suite = entry["suite"]
    result = {
        "workload" if suite == 4 else "query": entry["query"],
        "threads": threads,
        "contender": LABEL,
        "exec_ms": f"{ms:.6f}",
        "speedup_vs_df": f"{baseline / ms:.5f}",
        "verified": "true",
    }
    if suite == 1:
        result["intermediate_rows"] = intermediate_rows(connection, sql)
    elif suite == 2:
        result.update(plan_us=f"{plan_us:.3f}", sip_prune_pct="")
    elif suite == 4:
        result["used_wcoj"] = "false"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, help="export directory or manifest.json")
    parser.add_argument("--export-dir", type=Path, default=Path("/tmp/freejoin-data"))
    parser.add_argument("--out-dir", type=Path, help="override the manifest CSV directory")
    args = parser.parse_args()
    if duckdb.__version__ != VERSION:
        raise RuntimeError(f"Expected duckdb=={VERSION}, found {duckdb.__version__}")
    root = args.path or args.export_dir
    if root.is_dir():
        root /= "manifest.json"
    manifest = json.loads(root.read_text())
    out = args.out_dir or Path(manifest["results"])
    files = {}
    loaded = {}
    with duckdb.connect() as connection:
        for entry in manifest["queries"]:
            for name, filename in entry["tables"].items():
                if loaded.get(name) == filename:
                    continue
                quoted = '"' + name.replace('"', '""') + '"'
                connection.execute(
                    f"CREATE OR REPLACE TABLE {quoted} AS SELECT * FROM read_parquet(?)",
                    [str(root.parent / filename)],
                )
                loaded[name] = filename
            path = out / entry["file"]
            if path not in files:
                with path.open(newline="") as src:
                    reader = csv.DictReader(src)
                    rows = [row for row in reader if row["contender"] != LABEL]
                    if not rows or any(row["verified"] != "true" for row in rows):
                        raise ValueError(f"Missing or unverified measurements in {path}")
                    files[path] = (reader.fieldnames, rows)
            _, rows = files[path]
            for threads in (1, 8):
                (baseline,) = [
                    float(row["exec_ms"]) for row in rows
                    if row.get("query", row.get("workload")) == entry["query"]
                    and row["threads"] == str(threads)
                    and row["contender"] == "DataFusion-56-Native"
                ]
                result = measure(connection, entry, threads, baseline, 3 if manifest["fixture"] else 5)
                rows.append(result)
                print(f"{entry['query']} {threads}T  {result['exec_ms']} ms  verified")
    # Replace previous DuckDB rows only after all comparisons succeed.
    for path, (fields, rows) in files.items():
        tmp = path.with_suffix(".csv.tmp")
        with tmp.open("w", newline="") as dest:
            writer = csv.DictWriter(dest, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(path)


if __name__ == "__main__":
    main()

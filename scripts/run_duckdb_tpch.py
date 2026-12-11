#!/usr/bin/env python3
"""Time DuckDB 2.0.1 against DataFusion results on the exported lineitem Parquet."""
import argparse
import csv
import math
from pathlib import Path
from statistics import median
from time import perf_counter_ns

VERSION = "2.0.1"
QUERIES = {
    "Q6": (0, """
        SELECT SUM(l_extendedprice * l_discount) AS revenue
        FROM lineitem
        WHERE l_shipdate >= 8766 AND l_shipdate < 9131
          AND l_discount >= 0.05 AND l_discount <= 0.07 AND l_quantity < 24.0
    """),
    "Q1": (2, """
        SELECT l_returnflag, l_linestatus,
               SUM(l_quantity) AS sum_qty, SUM(l_extendedprice) AS sum_base_price,
               SUM(l_extendedprice * (1.0 - l_discount)) AS sum_disc_price,
               SUM(l_extendedprice * (1.0 - l_discount) * (1.0 + l_tax)) AS sum_charge,
               COUNT(l_quantity) AS count_order
        FROM lineitem WHERE l_shipdate <= 10471
        GROUP BY l_returnflag, l_linestatus
    """),
    "100K-Group": (1, """
        SELECT l_partkey,
               SUM(l_extendedprice * (1.0 - l_discount)) AS net_rev,
               COUNT(l_quantity) AS cnt
        FROM lineitem WHERE l_quantity < 40.0
        GROUP BY l_partkey
    """),
}
FIELDS = ["query", "threads", "contender", "compile_us", "exec_ms", "speedup_vs_df", "verified"]


def read_reference(path):
    reference = {}
    converters = {"i": int, "f": float, "n": lambda _: None}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            query = row["query"]
            width = QUERIES[query][0]
            key = (int(row["key0"]), int(row["key1"]))[:width]
            atoms = row["values"].split("|")
            values = tuple(converters[tag](atom) for tag, atom in zip(row["kind"], atoms, strict=True))
            groups = reference.setdefault((query, int(row["threads"])), {})
            if key in groups:
                raise ValueError(f"Duplicate DataFusion reference group {query} {key}")
            groups[key] = values
    return reference


def read_native_times(path):
    with path.open(newline="") as stream:
        return {
            (row["query"], int(row["threads"])): float(row["exec_ms"])
            for row in csv.DictReader(stream)
            if row["contender"] == "DataFusion-Native" and row["verified"] == "true"
        }


def verify(query, expected, rows, width):
    actual = {}
    for row in rows:
        key = tuple(row[:width])
        if key in actual:
            raise ValueError(f"{query} duplicate DuckDB group {key}")
        actual[key] = row[width:]
    if actual.keys() != expected.keys():
        raise ValueError(f"{query} group sets differ ({len(actual)} vs {len(expected)} rows)")
    for key, values in expected.items():
        for want, got in zip(values, actual[key], strict=True):
            if isinstance(want, float) and isinstance(got, float):
                equal = want == got or math.isclose(want, got, rel_tol=1e-9, abs_tol=0.0)
            else:
                equal = want == got and type(want) is type(got)
            if not equal:
                raise ValueError(f"{query} group {key} differs: expected {want!r}, got {got!r}")


def benchmark(connection, reference, native_times):
    results = []
    for threads in (1, 8):
        connection.execute(f"SET threads = {threads}")
        for query, (width, sql) in QUERIES.items():
            key = (query, threads)
            verify(query, reference[key], connection.execute(sql).fetchall(), width)
            for _ in range(2):
                connection.execute(sql).fetchall()
            samples = []
            for _ in range(5):
                start = perf_counter_ns()
                connection.execute(sql).fetchall()
                samples.append((perf_counter_ns() - start) / 1e6)
            elapsed = median(samples)
            results.append({
                "query": query, "threads": threads, "contender": f"DuckDB {VERSION}",
                "compile_us": "", "exec_ms": f"{elapsed:.6f}",
                "speedup_vs_df": f"{native_times[key] / elapsed:.6f}", "verified": "true",
            })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path, help="Parquet from jit-bench --suite 5 --export-tpch")
    parser.add_argument("--reference", type=Path, default=Path("docs/suite5_reference.csv"))
    parser.add_argument("--native", type=Path, default=Path("docs/suite5_pipeline_tpch.csv"))
    parser.add_argument("--output", type=Path, default=Path("docs/suite5_duckdb.csv"))
    args = parser.parse_args()

    try:
        import duckdb
    except ImportError:
        parser.error(f"Install duckdb=={VERSION} in the active Python environment")
    if duckdb.__version__ != VERSION:
        parser.error(f"Expected DuckDB {VERSION}, found {duckdb.__version__}")

    reference = read_reference(args.reference)
    native_times = read_native_times(args.native)
    expected = {(query, threads) for query in QUERIES for threads in (1, 8)}
    if reference.keys() != expected or native_times.keys() != expected:
        parser.error("DataFusion results must cover all three queries at both thread counts")
    with duckdb.connect(":memory:") as connection:
        connection.execute("CREATE TABLE lineitem AS SELECT * FROM read_parquet(?)", [str(args.parquet)])
        (rows,) = connection.execute("SELECT COUNT(*) FROM lineitem").fetchone()
        if rows != 10_000_000:
            parser.error(f"Expected the 10M-row export, found {rows:,} rows")
        results = benchmark(connection, reference, native_times)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()

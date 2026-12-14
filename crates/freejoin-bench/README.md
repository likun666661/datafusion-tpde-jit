# Free Join benchmarks

Run these commands from the workspace root. The fixture keeps Parquet, the
manifest, CSVs and figures together under `/tmp`.

```sh
RUSTFLAGS="-C target-cpu=native" cargo build --release --workspace
target/release/freejoin-bench --suite all --fixture --export-dir /tmp/freejoin-fixture
uv run --with 'duckdb==2.0.1' python scripts/run_duckdb_freejoin.py /tmp/freejoin-fixture
uv run --with matplotlib python scripts/plot_freejoin_figures.py --input-dir /tmp/freejoin-fixture/results
```

For the host run, omit `--fixture`. The CSVs then default to `docs/` and
the plots to `docs/figures/`.

```sh
target/release/freejoin-bench --suite all --export-dir /tmp/freejoin-data
uv run --with 'duckdb==2.0.1' python scripts/run_duckdb_freejoin.py /tmp/freejoin-data
uv run --with matplotlib python scripts/plot_freejoin_figures.py
```

Use `--suite 1`, `2`, `3` or `4` to run one suite. Each invocation replaces
the manifest with the selected queries. Set `FREEJOIN_EXPLAIN=1` to print
physical plans to stderr. The plotter needs all four completed CSVs.

## Reading the results

* Both engines load the same data into memory before timing. DataFusion
  resets the plan before every execution. DuckDB prepares the manifest SQL
  once per thread count. Each row reports the median after one warm-up and
  five samples (three on the fixture). Planning, reset, data loading, and
  verification are outside execution time. Trie and filter builds are timed.
* The first native 1T answer is the exact reference for every contender
  and thread count. Integer payloads and binary fractions keep the generated
  sums exactly representable. DuckDB replaces its own CSV rows only after
  verifying every query in the manifest.
* J1 has directed hub paths and separate six-vertex cliques. Two-hop paths
  through hubs terminate at sinks, bounding longer paths. The directed
  aliases share a single Parquet file. The clique query uses only edges with
  `src < dst`. The five-edge Bowtie shares one directed edge between its
  triangles. Counts use SQL bag semantics.
* J1 intermediate rows sum the actual outputs of joins below the final join.
  DataFusion supplies execution metrics and DuckDB supplies JSON profiles.
  Fused trie queries produce no intermediate tuple batches. Divide by the
  manifest's `input_rows` to measure expansion relative to one edge table.
* J2 uses analyzed key statistics. The misestimation run divides the largest
  input estimate by 100 and multiplies the others by 100. SIP pruning is
  the fraction discarded across probe filters, weighted by input rows.
* J3 applies dimension filters before building the core COLT indexes.
  J4 checks the physical plan for the guarded and forced cases.

The library targets bounded inner joins on Int64 equality keys. Fused global
aggregates support COUNT(*) and SUM of an Int64 or Float64 column or a
same-type column product. Direct cyclic row queries stream bounded batches.
Other plan shapes can continue through DataFusion. Use `freejoin_session`
with an optional `Arc<JitFusionRule>` to compose the two optimizer rules.

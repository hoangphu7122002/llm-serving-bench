# 40 — DuckDB vs Polars vs PySpark on the trace queries

*2026-10-22 · CPU only. Roadmap §4 "Extra": the same queries on three tools, to give a measured reason for the tool choice.
Code: `scripts/analysis/engine_compare.py` (test: `tests/unit/scripts/test_engine_compare.py`). Status: harness built and
checked on a 1 M-row sample; **the full 49 M-row run is still to do** (section 3), Spark has not run yet (no Java on the laptop).*

## 1. The three tools

```
 Polars   DataFrame library (Rust). In-process, multi-threaded, lazy API (scan_parquet -> plan -> collect).
          The project already uses it (src/workload/...). You write Python expressions.
 DuckDB   Embedded SQL analytics database. In-process too (no server), columnar, vectorised, reads Parquet directly.
          You write SQL. Spills to disk when the data is bigger than RAM.
 Spark    Distributed engine (JVM). Here in LOCAL mode: one machine, threads instead of executors. Pays a JVM start-up
          and serialisation cost; its value is scaling out to a cluster, which one laptop cannot show.
 Kafka    Not an analysis engine (a message log / streaming transport). Out of scope.
```

When each fits (reasoning, to be checked against section 3):
- Polars: data fits one machine, code is Python end to end, results feed numpy / matplotlib.
- DuckDB: same size class, but the question is naturally SQL (group-by, window, percentile); easy to share a query.
- Spark: data beyond one machine's RAM / disk, an existing cluster, or the team already runs Spark. 49 M rows x 4 numeric
  columns is a few hundred MB: far below that point.

## 2. What was measured

Columns `ts, source, in_tok, out_tok` of `data/traces/requests.parquet` (49.1 M rows, 353 MB). Same definitions as steps 1, 3, 4.

```
 Q1  p50 / p90 / p99 of in_tok and out_tok per source
       exact quantile, linear interpolation. polars: quantile(interpolation="linear"); duckdb: quantile_cont;
       spark: percentile (exact, NOT percentile_approx, so all three can be compared to 1e-6)
 Q2  requests per minute (bucket floor(ts/60)) per source: peak, mean over first..last bucket (empty minutes count 0), peak/mean
 Q3  prefill share = sum(in)/(sum(in)+sum(out)) per source and hour of day (floor(ts/3600) mod 24)
```

Method: each (engine, query) is a fresh child process; 3 runs; report run 1, median, best (wall s) and peak RSS (psutil, process
tree sampled every 20 ms, so the Spark JVM counts; includes interpreter + import, and for Spark the session start-up).
Spark session start-up is timed apart and not in the per-run times. The rows read are summed from Q2.
Agreement is checked across engines on every number (rtol 1e-6).

Honest limits:
- One machine (Apple M1 Pro, 16 GB), the laptop was not idle during the real run, so read ratios, not absolute seconds.
- Warm vs cold file cache: run 1 pays whatever the OS cache lacks, runs 2-3 are warm. A truly cold cache needs `sudo purge`
  (not done). A 353 MB file is mostly cached after the first read, so the three engines are compared warm.
- Local-mode Spark says nothing about cluster scaling. Peak RSS is process-tree RSS, not the engine's own accounting.
- Q1 groups a few sources only; the result tables are tiny, so the time is scan + aggregate, not output.

## 3. Numbers

### 1 M-row sample (every 49th row, 1,001,302 rows; DuckDB 2.0.0, Polars 1.44.2; smoke test, not the result)

```
 query  engine   run 1 (s)  median (s)  best (s)  peak RSS (MB)
 Q1     duckdb     0.14       0.05        0.04      269
 Q1     polars     0.16       0.01        0.01      206
 Q2     duckdb     0.08       0.01        0.01      122
 Q2     polars     0.10       0.02        0.01      216
 Q3     duckdb     0.08       0.01        0.01      107
 Q3     polars     0.11       0.02        0.02      273
```

DuckDB and Polars return the same numbers on all three queries (rtol 1e-6). Spark: skipped, no Java runtime
(`brew install openjdk@17`, then it runs without code change; the unit test also skips cleanly).
At 1 M rows everything is milliseconds: the sample only proves the harness and the agreement.

### Full 49 M rows

To fill after the real run (lead):

```
uv run --group engines python scripts/analysis/engine_compare.py /Users/hoangphu/Triton/data/traces/requests.parquet --out /tmp/engine_compare_full.md
```

Run it on an idle laptop; paste the table here and write the reading (which tool is fastest, memory, Spark start-up share).

Measured 2026-10-22 on one Apple M1 Pro, 16 GB, DuckDB 2.0.0, Polars 1.44.2, PySpark local mode (Java 17), file cache warm
(the file had just been read by the 1 M-row run; a cold cache was not measured). 49,063,752 rows read. Three runs per query, each in its
own process; Spark's start-up (JVM + SparkSession, 3.5-4.7 s) is not in its times.

```
 query  engine   run 1 (s)  median (s)  best (s)  peak RSS (MB)
 Q1     duckdb     8.40       4.95        4.50     2,481
 Q1     polars     2.46       3.00        2.46     2,834
 Q1     spark     18.25       5.25        4.36     1,320
 Q2     duckdb     0.32       0.28        0.26       212
 Q2     polars     1.19       0.55        0.52     1,910
 Q2     spark      4.56       1.22        1.12     1,389
 Q3     duckdb     0.36       0.33        0.28       273
 Q3     polars     4.00       4.00        2.76     3,653
 Q3     spark      4.38       1.62        1.21     1,590
```

All three engines return the same numbers on all three queries (rtol 1e-6; exact quantiles).

Reading (one machine, one run of three repeats: read the ranking, not the decimals):

- **Q2 and Q3 (a time bucket and a group by): DuckDB wins by a wide margin**, 0.28-0.33 s against 0.55-4.0 s for Polars and 1.2-1.6 s
  for Spark, with the smallest memory (212-273 MB against 1.9-3.7 GB for Polars). It reads only the columns it needs and aggregates
  while scanning.
- **Q1 (exact percentiles of two columns): the three are close** (3.0-5.3 s median). Polars is fastest and DuckDB slowest here; a
  percentile needs the whole column in memory, so DuckDB and Polars both use 2.5-2.8 GB while Spark spills and stays at 1.3 GB.
- **Spark on one machine is not faster than the single-node engines**, and its first run is 4-8 times slower than its median
  (JVM warm-up, 18 s on Q1), plus 4-5 s of start-up. Its edge is a cluster, which a 336 MB Parquet file of 49 M rows does not need.
  The data fits one laptop, so the tool choice for this project is DuckDB for the group-by queries and Polars for the step-by-step
  pipelines; Spark would only matter at terabytes or on a shared cluster.
- Kafka is not an analysis engine (a message log); the project's request stream is handled by the gateway queue and SQS, not by Kafka.
- Not measured: a cold file cache (`sudo purge`), more than 3 repeats, memory under a cap, Spark with tuned partitions.

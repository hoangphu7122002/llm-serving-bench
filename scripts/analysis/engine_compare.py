"""Same three trace queries on DuckDB vs Polars vs PySpark (local mode): wall time, peak memory, same numbers? (roadmap §4 Extra)

    uv run --group engines python scripts/analysis/engine_compare.py data/traces/requests.parquet \
        [--engines duckdb,polars,spark] [--reps 3] [--out /tmp/engine_compare.md]

Queries (columns ts, source, in_tok, out_tok of requests.parquet; ts = seconds since trace start, as the s1/s3/s4 steps use it):
  Q1 p50 / p90 / p99 of in_tok and out_tok per source          exact, linear interpolation: polars quantile(interpolation="linear"),
                                                               duckdb quantile_cont, spark percentile (NOT percentile_approx)
  Q2 requests per minute (bucket floor(ts/60)) per source      rows, buckets (first..last, empty ones count), peak, peak / mean
  Q3 prefill share sum(in)/(sum(in)+sum(out)) per source and hour of day (floor(ts/3600) mod 24)
Each (engine, query) runs in its own child process so peak memory (psutil: RSS of the child + its children, e.g. the Spark JVM,
sampled every 20 ms, includes interpreter + import + Spark start-up) is not polluted by another query. The child times `--reps` runs;
the Spark session start-up is timed apart. The first run (run 1) is reported next to the median: page cache is whatever the OS
holds (a truly cold cache needs `sudo purge`, not done here). Needs Java for Spark; without it the Spark part is skipped with a message.
Pure helpers (no engine): q2_result / q3_result / compare / render; tests: tests/unit/scripts/test_engine_compare.py.
"""

# ruff: noqa: E501
from __future__ import annotations

import argparse
import json
import math
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

QUERIES = ("q1", "q2", "q3")
ENGINES = ("duckdb", "polars", "spark")
PCTS = (0.5, 0.9, 0.99)
COLS = ("in_tok", "out_tok")
RTOL = 1e-6  # all three use exact quantiles with linear interpolation, so results should agree to float noise
Result = dict[str, float]  # flat "source|part|key" -> number, the common shape every engine is reduced to


def key(*parts) -> str:
    return "|".join(str(p) for p in parts)


def q1_names() -> list[str]:
    return [f"{c}|p{int(p * 100)}" for c in COLS for p in PCTS]


# ---------------------------------------------------------------- engines (heavy imports stay inside)
def run_duckdb(q: str, path: str) -> Result:
    import duckdb

    src = f"read_parquet('{path}')"
    if q == "q1":
        cols = ", ".join(f"quantile_cont({c}, {p})" for c in COLS for p in PCTS)
        rows = duckdb.sql(f"SELECT source, {cols} FROM {src} GROUP BY source").fetchall()
        return {key(r[0], n): float(v) for r in rows for n, v in zip(q1_names(), r[1:], strict=True)}
    if q == "q2":
        rows = duckdb.sql(
            f"""WITH m AS (SELECT source, floor(ts/60)::BIGINT AS b, count(*) AS n FROM {src} GROUP BY 1, 2)
                SELECT source, sum(n), max(b) - min(b) + 1, max(n) FROM m GROUP BY source"""
        ).fetchall()
        return q2_result(rows)
    rows = duckdb.sql(
        f"""SELECT source, (floor(ts/3600)::BIGINT % 24) AS h, sum(in_tok)::DOUBLE, sum(out_tok)::DOUBLE
            FROM {src} GROUP BY 1, 2"""
    ).fetchall()
    return q3_result(rows)


def run_polars(q: str, path: str) -> Result:
    import polars as pl

    lf = pl.scan_parquet(path).select("ts", "source", "in_tok", "out_tok")
    if q == "q1":
        aggs = [pl.col(c).quantile(p, interpolation="linear").alias(f"{c}|p{int(p * 100)}") for c in COLS for p in PCTS]
        df = lf.group_by("source").agg(aggs).collect()
        return {key(r["source"], n): float(r[n]) for r in df.iter_rows(named=True) for n in q1_names()}
    if q == "q2":
        m = (
            lf.with_columns((pl.col("ts") / 60).floor().cast(pl.Int64).alias("b"))
            .group_by("source", "b")
            .agg(pl.len().alias("n"))
            .group_by("source")
            .agg(
                pl.col("n").sum().alias("rows"),
                (pl.col("b").max() - pl.col("b").min() + 1).alias("nb"),
                pl.col("n").max().alias("pk"),
            )
            .collect()
        )
        return q2_result(m.select("source", "rows", "nb", "pk").iter_rows())
    df = (
        lf.with_columns(((pl.col("ts") / 3600).floor().cast(pl.Int64) % 24).alias("h"))
        .group_by("source", "h")
        .agg(pl.col("in_tok").sum().cast(pl.Float64), pl.col("out_tok").sum().cast(pl.Float64))
        .collect()
    )
    return q3_result(df.select("source", "h", "in_tok", "out_tok").iter_rows())


def spark_session():
    from pyspark.sql import SparkSession

    return (
        SparkSession.builder.master("local[*]")
        .appName("engine_compare")
        .config("spark.ui.enabled", "false")
        .config("spark.driver.memory", "6g")
        .config("spark.sql.shuffle.partitions", "16")
        .getOrCreate()
    )


def run_spark(q: str, path: str, spark) -> Result:
    spark.read.parquet(path).createOrReplaceTempView("t")
    if q == "q1":
        cols = ", ".join(f"percentile({c}, {p})" for c in COLS for p in PCTS)
        out = spark.sql(f"SELECT source, {cols} FROM t GROUP BY source").collect()
        return {key(r[0], n): float(v) for r in out for n, v in zip(q1_names(), list(r)[1:], strict=True)}
    if q == "q2":
        out = spark.sql(
            """WITH m AS (SELECT source, CAST(floor(ts/60) AS BIGINT) AS b, count(*) AS n FROM t GROUP BY 1, 2)
               SELECT source, sum(n), max(b) - min(b) + 1, max(n) FROM m GROUP BY source"""
        ).collect()
        return q2_result(tuple(r) for r in out)
    out = spark.sql(
        """SELECT source, CAST(floor(ts/3600) AS BIGINT) % 24 AS h, CAST(sum(in_tok) AS DOUBLE), CAST(sum(out_tok) AS DOUBLE)
           FROM t GROUP BY 1, 2"""
    ).collect()
    return q3_result(tuple(r) for r in out)


# ---------------------------------------------------------------- pure helpers
def q2_result(rows) -> Result:
    """rows: (source, requests, buckets first..last, peak bucket count) -> counts + peak / mean ratio."""
    out: Result = {}
    for s, n, nb, pk in rows:
        out[key(s, "requests")] = float(n)
        out[key(s, "minutes")] = float(nb)
        out[key(s, "peak_rpm")] = float(pk)
        out[key(s, "peak_over_mean")] = float(pk) / (float(n) / float(nb))
    return out


def q3_result(rows) -> Result:
    """rows: (source, hour of day, sum in_tok, sum out_tok) -> prefill share per (source, hour)."""
    return {key(s, f"h{int(h):02d}", "prefill_share"): float(i) / (float(i) + float(o)) for s, h, i, o in rows}


def compare(a: Result, b: Result, rtol: float = RTOL) -> list[str]:
    """Differences between two normalized results (empty list = same numbers within rtol)."""
    diffs = [f"missing in one side: {k}" for k in sorted(set(a) ^ set(b))]
    for k in sorted(set(a) & set(b)):
        if not math.isclose(a[k], b[k], rel_tol=rtol, abs_tol=1e-9):
            diffs.append(f"{k}: {a[k]!r} vs {b[k]!r}")
    return diffs


def render(metrics: dict, startup: dict, checks: dict, meta: dict) -> str:
    lines = [
        f"Input `{meta['path']}`, {meta['rows']:,} rows read (summed from Q2). {meta['reps']} runs per query; wall seconds.",
        "",
        "| query | engine | run 1 (s) | median (s) | best (s) | peak RSS (MB) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for q in QUERIES:
        for e in ENGINES:
            if (e, q) in metrics:
                m = metrics[(e, q)]
                t = m["times"]
                lines.append(f"| {q.upper()} | {e} | {t[0]:.2f} | {statistics.median(t):.2f} | {min(t):.2f} | {m['peak_mb']:,.0f} |")
    su = ", ".join(f"{q.upper()} {s:.1f} s" for q, s in startup.items())
    lines += ["", "Spark session start-up (JVM + SparkSession, once per child process, not in the times above): " + (su or "n/a"), ""]
    for q in QUERIES:
        c = checks.get(q)
        if c is not None:
            lines.append(f"- {q.upper()} agreement across engines (rtol {RTOL:g}): " + ("same numbers" if not c else f"DIFFERENT, e.g. {c[0]}"))
    return "\n".join(lines)


# ---------------------------------------------------------------- measurement
class PeakRss:
    """Samples RSS of a process tree (a child and e.g. the Spark JVM under it) and keeps the max."""

    def __init__(self, pid: int):
        import psutil

        self.proc, self.peak, self._stop = psutil.Process(pid), 0, threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        import psutil

        while not self._stop.is_set():
            try:
                procs = [self.proc, *self.proc.children(recursive=True)]
                self.peak = max(self.peak, sum(p.memory_info().rss for p in procs))
            except psutil.Error:
                pass
            time.sleep(0.02)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()


def spark_unavailable() -> str | None:
    """None if Spark can run, else why not (Java missing / pyspark missing)."""
    if shutil.which("java") is None or subprocess.run(["java", "-version"], capture_output=True).returncode != 0:
        return "no Java runtime found (PySpark needs a JDK 17+; e.g. `brew install openjdk@17`)"
    try:
        import pyspark  # noqa: F401
    except ImportError:
        return "pyspark not installed (run with `uv run --group engines ...`)"
    return None


def child(engine: str, q: str, path: str, reps: int) -> dict:
    """Runs inside the child process: time `reps` runs of one query; Spark start-up timed apart."""
    startup, spark = 0.0, None
    if engine == "spark":
        t0 = time.perf_counter()
        spark = spark_session()
        spark.sparkContext.setLogLevel("ERROR")
        startup = time.perf_counter() - t0
    times, result = [], {}
    for _ in range(reps):
        t0 = time.perf_counter()
        if engine == "spark":
            result = run_spark(q, path, spark)
        else:
            result = {"duckdb": run_duckdb, "polars": run_polars}[engine](q, path)
        times.append(time.perf_counter() - t0)
    return {"times": times, "startup": startup, "result": result}


def spawn(engine: str, q: str, path: str, reps: int) -> dict:
    cmd = [sys.executable, str(Path(__file__).resolve()), "--child", engine, q, path, str(reps)]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    with PeakRss(p.pid) as mem:
        out, err = p.communicate()
    if p.returncode != 0:
        raise RuntimeError(f"{engine} {q} failed: {err[-800:]}")
    m = json.loads(out.strip().splitlines()[-1])
    m["peak_mb"] = mem.peak / 2**20
    return m


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("path", nargs="?")
    ap.add_argument("--engines", default=",".join(ENGINES))
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", help="write the markdown table here (default: print only)")
    ap.add_argument("--child", nargs=4, metavar=("ENGINE", "Q", "PATH", "REPS"), help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.child:
        e, q, p, r = a.child
        print(json.dumps(child(e, q, p, int(r))))
        return 0
    if not a.path:
        ap.error("path required")
    engines = [e for e in a.engines.split(",") if e]
    if "spark" in engines and (why := spark_unavailable()):
        print(f"SKIP spark: {why}", file=sys.stderr)
        engines.remove("spark")
    metrics, startup, results = {}, {}, {}
    for q in QUERIES:
        for e in engines:
            print(f"running {e} {q} ...", file=sys.stderr)
            m = spawn(e, q, a.path, a.reps)
            results[(e, q)] = m.pop("result")
            if e == "spark":
                startup[q] = m["startup"]
            metrics[(e, q)] = m
    rows = int(sum(v for k, v in results[(engines[0], "q2")].items() if k.endswith("|requests")))
    checks = {q: [d for e in engines[1:] for d in compare(results[(engines[0], q)], results[(e, q)])] for q in QUERIES}
    text = render(metrics, startup, checks, {"path": a.path, "rows": rows, "reps": a.reps})
    if a.out:
        Path(a.out).write_text(text + "\n")
    print(text)
    return 1 if any(checks.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())

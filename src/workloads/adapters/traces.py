"""F3 step 0: download the request traces and normalize them into one Parquet table.

    make traces                              (= PYTHONPATH=src uv run python -m workloads.adapters.traces)
    make traces ARGS="--sources burstgpt"    (a subset)

    → data/traces/raw/<source>.csv           downloaded once (~2 GB in total), kept for re-runs
    → data/traces/requests.parquet           one row per request, schema in workloads/domain/trace_schema.py

Prints one summary row per source. Sources, versions and licenses: src/workloads/README.md.
ShareGPT sessions (no timestamps) are handled in step 5, from the corpus download.
"""

from __future__ import annotations

import argparse
import time
import urllib.request
from pathlib import Path

import polars as pl

from workloads.domain.trace_schema import COLUMNS, SOURCES

DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "traces"

# fixed dtypes so the sources concatenate without casting
DTYPES = {
    "ts": pl.Float64,
    "source": pl.String,
    "kind": pl.String,
    "in_tok": pl.Int64,
    "out_tok": pl.Int64,
    "session_id": pl.String,
    "elapsed_s": pl.Float64,
}


def download(source: str, raw_dir: Path) -> Path:
    """Download a source once; a partial download (.part) is restarted, a finished one is reused."""
    dest = raw_dir / f"{source}.csv"
    if not dest.exists():
        raw_dir.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".csv.part")
        t0 = time.monotonic()
        print(f"[traces] downloading {source} …", flush=True)
        urllib.request.urlretrieve(SOURCES[source].url, tmp)
        tmp.rename(dest)
        print(f"[traces] {source}: {dest.stat().st_size / 1e9:.2f} GB in {time.monotonic() - t0:.0f} s")
    return dest


def _azure(path: Path, source: str) -> pl.LazyFrame:
    t = pl.col("TIMESTAMP").str.to_datetime("%Y-%m-%d %H:%M:%S%.f%z")
    day0 = t.min().dt.truncate("1d")
    return pl.scan_csv(path).select(
        ts=(t - day0).dt.total_microseconds() / 1e6,
        source=pl.lit(source),
        kind=pl.lit(source.removeprefix("azure-")),
        in_tok=pl.col("ContextTokens"),
        out_tok=pl.col("GeneratedTokens"),
        session_id=pl.lit(None),
        elapsed_s=pl.lit(None),
    )


def _burstgpt(path: Path, source: str) -> pl.LazyFrame:
    # Timestamp = seconds since 00:00 of the dataset's first day; part 3 starts on day 225 → shift to day 0
    t = pl.col("Timestamp")
    return pl.scan_csv(path, schema_overrides={"Session ID": pl.String}).select(
        ts=t - (t.min() // 86400) * 86400,
        source=pl.lit(source),
        kind=pl.when(pl.col("Log Type") == "Conversation log").then(pl.lit("conv")).otherwise(pl.lit("api")),
        in_tok=pl.col("Request tokens"),
        out_tok=pl.col("Response tokens"),
        session_id=pl.col("Session ID"),
        elapsed_s=pl.col("Elapsed time"),
    )


READERS = {"azure-conv": _azure, "azure-code": _azure, "burstgpt": _burstgpt}


def normalize(source: str, path: Path) -> pl.LazyFrame:
    """Raw CSV → the common schema, invalid rows dropped (same rule as trace_schema.is_valid)."""
    lf = READERS[source](path, source).cast(DTYPES)
    return lf.filter((pl.col("in_tok") > 0) & (pl.col("out_tok") > 0)).select(COLUMNS)


def summarize(df: pl.DataFrame) -> pl.DataFrame:
    return (
        df.group_by("source")
        .agg(
            rows=pl.len(),
            days=(pl.col("ts").max() - pl.col("ts").min()) / 86400,
            in_p50=pl.col("in_tok").median(),
            in_p99=pl.col("in_tok").quantile(0.99),
            out_p50=pl.col("out_tok").median(),
            out_p99=pl.col("out_tok").quantile(0.99),
            sessions=pl.col("session_id").n_unique() - pl.col("session_id").is_null().any().cast(pl.UInt32),
        )
        .sort("source")
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", default=",".join(SOURCES), help="comma-separated (default: all)")
    ap.add_argument("--out", type=Path, default=DATA_DIR / "requests.parquet")
    a = ap.parse_args()

    frames, raw_rows = [], {}
    for s in a.sources.split(","):
        path = download(s, DATA_DIR / "raw")
        raw_rows[s] = pl.scan_csv(path).select(pl.len()).collect().item()
        frames.append(normalize(s, path))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    pl.concat(frames).sink_parquet(a.out)

    df = pl.read_parquet(a.out)
    summary = summarize(df).with_columns(
        dropped=pl.col("source").replace_strict(raw_rows, return_dtype=pl.Int64) - pl.col("rows")
    )
    with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=1, tbl_hide_dataframe_shape=True):
        print(summary)
    print(f"[traces] {df.height:,} rows → {a.out} ({a.out.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()

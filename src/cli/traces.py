"""make traces — F3 step 0: download the request traces → data/traces/requests.parquet.

    make traces                              (= PYTHONPATH=src uv run python -m cli.traces)
    make traces ARGS="--sources burstgpt"    (a subset)

Prints one summary row per source (rows, days, p50/p99 lengths, sessions, dropped rows).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from workload.traces.adapters import DATA_DIR, download, normalize, summarize
from workload.traces.domain import SOURCES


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

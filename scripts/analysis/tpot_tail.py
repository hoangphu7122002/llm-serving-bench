"""Per-request TTFT / TPOT by prompt-length bucket from pulled level files.

usage: tpot_tail.py LABEL=path/to/rep1_U=225.parquet [LABEL=path ...]
Reads only status=ok rows with >=2 tokens. TPOT = mean gap between tokens.
Prints p50/p90 per bucket and the share of requests above the standard TPOT limit (configs/slo.yaml).
"""
import sys

import polars as pl

TPOT_LIMIT_S = 0.050
BUCKETS = (("<1k", 0, 1000), ("1-3k", 1000, 3000), (">=3k", 3000, 10**9))


def load(path: str) -> pl.DataFrame:
    d = pl.read_parquet(path).filter((pl.col("status") == "ok") & (pl.col("token_times").list.len() >= 2))
    return d.with_columns(
        ttft=pl.col("token_times").list.first() - pl.col("t_send"),
        tpot=(pl.col("token_times").list.last() - pl.col("token_times").list.first())
        / (pl.col("token_times").list.len() - 1),
    )


def main(args: list[str]) -> None:
    for arg in args:
        label, path = arg.split("=", 1)
        d = load(path)
        print(f"{label}: n={d.height} tpot>{TPOT_LIMIT_S * 1000:.0f}ms share={(d['tpot'] > TPOT_LIMIT_S).mean():.3f}")
        for name, lo, hi in BUCKETS:
            b = d.filter((pl.col("in_tok") >= lo) & (pl.col("in_tok") < hi))
            print(
                f"  {name:5s} n={b.height:4d} ttft p50 {b['ttft'].median():.2f} p90 {b['ttft'].quantile(0.9):.2f}"
                f" | tpot p50 {b['tpot'].median() * 1000:.0f} p90 {b['tpot'].quantile(0.9) * 1000:.0f} ms"
            )


if __name__ == "__main__":
    main(sys.argv[1:])

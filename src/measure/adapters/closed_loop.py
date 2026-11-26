"""Closed-loop helpers: keep exactly C requests in flight (Z = 0) and read the result back.

A capacity-in-C experiment is a normal `cli.run` experiment whose workload spec has zero think time.
`derive_experiment` writes that variant next to the run (the original spec files stay untouched).
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import yaml

from shared.paths import RESULTS_DIR

THINK_TIME_CSV = RESULTS_DIR / "traces" / "think_time.csv"
DEFAULT_START_SPREAD_S = 2.0  # stagger the first requests a little; the spec's think time would be 0 here


def derive_experiment(exp_path: Path, run_dir: Path) -> Path:
    """Write run_dir/experiment.yaml + workload.yaml (Z = 0) (derived); return the first."""
    from shared.config import load_experiment

    exp = load_experiment(exp_path)
    spec = yaml.safe_load(Path(exp["workload"]).read_text())
    spec["think"] = {"fixed_s": 0}
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "workload.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
    exp["workload"] = str(run_dir / "workload.yaml")
    exp["search"] = {"start_spread_s": DEFAULT_START_SPREAD_S, **exp.get("search", {})}
    out = run_dir / "experiment.yaml"
    out.write_text(yaml.safe_dump(exp, sort_keys=False))
    return out


def think_times(path: Path = THINK_TIME_CSV) -> tuple[float, float]:
    """(mean, median) think time in seconds of the all-sessions group."""
    row = pl.read_csv(path).filter(pl.col("group") == "all").row(0, named=True)
    return row["z_mean_s"], row["z_median_s"]


def mean_e2e_s(level_parquet: Path) -> float | None:
    """Mean end-to-end latency of the successful requests of one measured level."""
    df = pl.read_parquet(level_parquet).filter(
        (pl.col("status") == "ok") & (pl.col("token_times").list.len() > 0)
    )
    if df.is_empty():
        return None
    return df.select((pl.col("token_times").list.last() - pl.col("t_send")).mean()).item()

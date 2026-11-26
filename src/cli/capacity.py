"""Capacity in concurrent requests C (Z = 0), then users by Little's law.

    PYTHONPATH=src python -m cli.capacity configs/experiments/<name>.yaml [--run-dir results/<exp>/<run_id>]

Runs the usual capacity search (doubling + bisection, 3 SLO tiers, pass ≥ 90 %) over C with exactly C requests
in flight (think time 0), recording the same files as `make run`. Then per tier: C_max, mean E2E R at C_max,
U = C·(R + Z̄)/R with Z̄ = mean think time (results/traces/think_time.csv), and U at the median (sensitivity).
Output: capacity.json + a printed table in the run dir. Resumable with --run-dir.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from cli.run import ROOT, run_experiment
from measure.adapters.closed_loop import derive_experiment, mean_e2e_s, think_times
from measure.domain.little import CapacityRow, capacity_rows
from shared.config import load_experiment


def run_capacity(exp_path: Path, argv: list[str], run_dir: Path | None = None) -> dict:
    exp = load_experiment(exp_path)
    # BENCH_RESULTS_DIR: dry runs / tests keep runs.csv and default run dirs out of the repo's results/
    results = Path(exp.get("results_dir") or os.environ.get("BENCH_RESULTS_DIR") or ROOT / "results")
    run_dir = run_dir or results / exp["name"] / time.strftime("%Y%m%d-%H%M%S")
    out = run_experiment(derive_experiment(exp_path, run_dir), argv=argv, run_dir=run_dir)
    c_max: dict[str, int] = out["users"]  # in this experiment "users" means concurrent requests C
    r_mean = {
        tier: (mean_e2e_s(run_dir / "levels" / f"U={c}.parquet") if c > 0 else None)
        for tier, c in c_max.items()
    }
    z_mean, z_median = think_times()
    rows = capacity_rows(c_max, r_mean, z_mean, z_median)
    report = {"z_mean_s": z_mean, "z_median_s": z_median, "tiers": [r.__dict__ for r in rows]}
    (run_dir / "capacity.json").write_text(json.dumps(report, indent=2) + "\n")
    return {"run_dir": str(run_dir), "rows": rows, "z_mean_s": z_mean, "z_median_s": z_median}


def format_table(rows: list[CapacityRow], z_mean: float, z_median: float) -> str:
    lines = [
        f"{'tier':<10}{'C_max':>7}{'R_mean_s':>10}{f'U (Z={z_mean:.0f}s)':>16}{f'U (Z={z_median:.0f}s)':>16}"
    ]
    for r in rows:
        rs = f"{r.r_mean_s:.2f}" if r.r_mean_s is not None else "-"
        lines.append(f"{r.tier:<10}{r.c_max:>7}{rs:>10}{r.users_mean_z:>16.0f}{r.users_median_z:>16.0f}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", type=Path)
    ap.add_argument("--run-dir", type=Path, help="resume into an existing run directory")
    a = ap.parse_args()
    out = run_capacity(a.experiment, argv=["python", "-m", "cli.capacity", *sys.argv[1:]], run_dir=a.run_dir)
    print(format_table(out["rows"], out["z_mean_s"], out["z_median_s"]))
    print(out["run_dir"])


if __name__ == "__main__":
    main()

"""Trace analysis (F3), one step per sub-command.

    make analysis STEP=lengths   (= PYTHONPATH=src uv run python -m cli.analysis lengths)

lengths  step 1 — request-length distributions per source
         → results/traces/lengths.csv · fig_lengths_cdf.png · fig_lengths_in_out.png
Input: data/traces/requests.parquet (make traces, or make data-pull DATA_TAG=v2).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from workload.analysis.s1_lengths.adapters import length_table, plot_cdf, plot_in_out
from workload.analysis.s1_lengths.domain import Reference
from workload.spec.domain.spec import WorkloadSpec

ROOT = Path(__file__).resolve().parents[2]


def lengths(traces: Path, out: Path, spec_path: Path) -> None:
    spec = WorkloadSpec.from_yaml(spec_path.read_text())
    c = spec.classes[0]
    ref = Reference(spec.name, int(c.first_tok.median), int(c.out_tok.median))
    lf = pl.scan_parquet(traces)
    out.mkdir(parents=True, exist_ok=True)
    table = length_table(lf)
    table.write_csv(out / "lengths.csv", float_precision=1)
    plot_cdf(lf, ref, out / "fig_lengths_cdf.png")
    plot_in_out(lf, ref, out / "fig_lengths_in_out.png")
    with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=0, tbl_hide_dataframe_shape=True):
        print(table)
    print(f"[analysis] lengths → {out}/lengths.csv, fig_lengths_cdf.png, fig_lengths_in_out.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["lengths"])
    ap.add_argument("--traces", type=Path, default=ROOT / "data/traces/requests.parquet")
    ap.add_argument("--out", type=Path, default=ROOT / "results/traces")
    ap.add_argument("--reference", type=Path, default=ROOT / "workloads/specs/synthetic-1000x250.yaml")
    a = ap.parse_args()
    lengths(a.traces, a.out, a.reference)


if __name__ == "__main__":
    main()

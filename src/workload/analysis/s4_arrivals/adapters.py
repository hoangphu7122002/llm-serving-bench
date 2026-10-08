"""F3 step 4 — arrivals.csv and fig_arrivals.png from data/traces/requests.parquet (polars + matplotlib)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from workload.analysis.s4_arrivals.domain import (  # noqa: E402
    HOUR,
    MINUTE,
    bucket_counts,
    hour_of_day_profile,
    interarrival_cv,
    peak_factor,
)


def arrival_stats(ts: np.ndarray) -> dict:
    """One table row for one source: rate, peak factors (per minute, per hour) and inter-arrival CV."""
    ts = np.sort(ts)
    minutes, hours = bucket_counts(ts, MINUTE), bucket_counts(ts, HOUR)
    return {
        "requests": len(ts),
        "span_h": len(hours),
        "mean_rpm": len(ts) / len(minutes),
        "peak_minute_rpm": int(minutes.max()),
        "peak_minute_factor": peak_factor(minutes),
        "peak_hour_factor": peak_factor(hours),
        "cv": interarrival_cv(ts),
    }


def arrival_table(sources: dict[str, np.ndarray]) -> pl.DataFrame:
    return pl.DataFrame([{"source": s, **arrival_stats(t)} for s, t in sorted(sources.items())])


def plot_arrivals(sources: dict[str, np.ndarray], path: Path) -> None:
    """Top: requests/min per hour over the whole span. Bottom: mean load per hour of day, ÷ own mean."""
    fig, (a, b) = plt.subplots(2, 1, figsize=(11, 7))
    for s, t in sorted(sources.items()):
        hourly = bucket_counts(t, HOUR)
        a.plot(np.arange(len(hourly)) / 24, hourly / 60, label=s, lw=0.8)
        prof = hour_of_day_profile(hourly, int(t.min() // HOUR) % 24)
        b.plot(range(24), prof / prof.mean(), marker="o", label=s)
    a.set(xlabel="day since trace start", ylabel="requests / min (hourly mean)", yscale="log")
    a.set_title("Arrival rate")
    b.set(xlabel="hour of day (trace clock)", ylabel="load ÷ mean", title="Daily profile")
    for ax in (a, b):
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run(traces: Path, out: Path) -> None:
    """Step 4 → arrivals.csv · fig_arrivals.png."""
    df = pl.scan_parquet(traces).select("source", "ts").collect()
    sources = {k[0]: g["ts"].to_numpy() for k, g in df.partition_by("source", as_dict=True).items()}
    table = arrival_table(sources)
    table.write_csv(out / "arrivals.csv", float_precision=3)
    plot_arrivals(sources, out / "fig_arrivals.png")
    with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=2, tbl_hide_dataframe_shape=True):
        print(table)
    print(f"[analysis] arrivals → {out}/arrivals.csv, fig_arrivals.png")

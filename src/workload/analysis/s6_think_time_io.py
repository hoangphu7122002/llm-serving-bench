"""F3 step 6 — think_time.csv + fig_think_time.png from BurstGPT sessions."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from workload.analysis.s5_sessions.domain import session_turns  # noqa: E402
from workload.analysis.s6_think_time.domain import (  # noqa: E402
    BUCKETS,
    MAX_GAP_S,
    keep_mask,
    summarize,
    think_times,
)


def pair_times(lf: pl.LazyFrame) -> tuple[np.ndarray, np.ndarray]:
    """(Z, next turn) for every consecutive request pair inside a session."""
    df = lf.filter(pl.col("session_id").is_not_null()).select("session_id", "ts", "elapsed_s").collect()
    order, turn = session_turns(df["session_id"].to_numpy(), df["ts"].to_numpy())
    df = df[order.tolist()]
    return think_times(turn, df["ts"].to_numpy(), df["elapsed_s"].to_numpy())


def think_table(z: np.ndarray, next_turn: np.ndarray) -> pl.DataFrame:
    """One row per group — `all` first (s7 reads z_median_s / z_p90_s from it), then by turn bucket."""
    rows = [{"group": "all", **summarize(z)}]
    for name, lo, hi in BUCKETS:
        sel = (next_turn >= lo) & (next_turn <= hi)
        rows.append({"group": name, **summarize(z[sel])})
    return pl.DataFrame(rows)


def plot_think(z: np.ndarray, table: pl.DataFrame, path: Path) -> None:
    kept = z[keep_mask(z)]
    row = table.filter(pl.col("group") == "all").row(0, named=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    edges = np.logspace(0, np.log10(MAX_GAP_S), 50)
    axes[0].hist(np.clip(kept, 1, None), bins=edges, color="C0")
    axes[0].set(xscale="log", xlabel="think time Z (s)", ylabel="turn pairs", title="Think time Z")
    xs = np.sort(kept)
    axes[1].plot(np.clip(xs, 1, None), np.arange(1, len(xs) + 1) / len(xs))
    axes[1].set(xscale="log", xlabel="think time Z (s)", ylabel="share ≤ x", title="CDF of Z")
    for ax in axes:
        for key, c in (("z_median_s", "g"), ("z_p90_s", "r")):
            ax.axvline(max(row[key], 1), color=c, ls="--", lw=1, label=f"{key[2:-2]} {row[key]:.0f}s")
        ax.grid(alpha=0.3)
    axes[1].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run(traces: Path, out: Path) -> None:
    """Step 6 → think_time.csv · fig_think_time.png (BurstGPT only: the only source with session ids)."""
    z, next_turn = pair_times(pl.scan_parquet(traces))
    table = think_table(z, next_turn)
    table.write_csv(out / "think_time.csv", float_precision=3)
    plot_think(z, table, out / "fig_think_time.png")
    with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=3, tbl_hide_dataframe_shape=True):
        print(table)
    print(f"[analysis] think time → {out}/think_time.csv, fig_think_time.png")

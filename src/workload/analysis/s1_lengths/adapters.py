"""F3 step 1 — length tables and figures from data/traces/requests.parquet (polars + matplotlib)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from shared.paths import SPECS_DIR  # noqa: E402
from workload.analysis.s1_lengths.domain import QUANTILES, Reference, log_edges  # noqa: E402
from workload.spec.domain.spec import WorkloadSpec  # noqa: E402

MEASURES = {"in_tok": "prompt tokens", "out_tok": "output tokens"}


def length_table(lf: pl.LazyFrame) -> pl.DataFrame:
    """One row per source × measure: count, mean, quantiles, max."""
    rows = []
    for col in MEASURES:
        q = [pl.col(col).quantile(p).alias(f"p{p * 100:g}") for p in QUANTILES]
        rows.append(
            lf.group_by("source")
            .agg(
                pl.len().alias("requests"),
                pl.col(col).mean().alias("mean"),
                *q,
                pl.col(col).max().alias("max"),
            )
            .with_columns(measure=pl.lit(col))
        )
    return (
        pl.concat([r.collect() for r in rows])
        .sort("measure", "source")
        .select("measure", "source", pl.exclude("measure", "source"))
    )


def cdf(values: np.ndarray, edges: list[float]) -> np.ndarray:
    """Share of requests with a length ≤ each edge."""
    return np.searchsorted(np.sort(values), edges, side="right") / len(values)


def plot_cdf(lf: pl.LazyFrame, ref: Reference, path: Path) -> None:
    edges = log_edges(1, 100_000)
    sources = sorted(lf.select("source").unique().collect()["source"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, (col, label) in zip(axes, MEASURES.items(), strict=True):
        for s in sources:
            v = lf.filter(pl.col("source") == s).select(col).collect()[col].to_numpy()
            ax.plot(edges, cdf(v, edges), label=s)
        ax.axvline(getattr(ref, col), color="k", ls="--", lw=1, label=f"{ref.label} ({getattr(ref, col)})")
        ax.set(xscale="log", xlabel=label, title=f"CDF of {label}")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("share of requests ≤ x")
    axes[1].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_in_out(lf: pl.LazyFrame, ref: Reference, path: Path, sample: int = 2_000_000, seed: int = 0) -> None:
    """2-D histogram prompt × output per source (log axes): where requests sit vs the synthetic workload."""
    edges = log_edges(1, 100_000, per_decade=10)
    sources = sorted(lf.select("source").unique().collect()["source"])
    fig, axes = plt.subplots(1, len(sources), figsize=(4.2 * len(sources), 4), sharey=True)
    for ax, s in zip(np.atleast_1d(axes), sources, strict=True):
        df = lf.filter(pl.col("source") == s).select("in_tok", "out_tok").collect()
        if df.height > sample:
            df = df.sample(sample, seed=seed)
        h, _, _ = np.histogram2d(df["in_tok"].to_numpy(), df["out_tok"].to_numpy(), bins=[edges, edges])
        ax.pcolormesh(
            edges, edges, (h / h.sum()).T, norm=matplotlib.colors.LogNorm(vmin=1e-6), cmap="viridis"
        )
        ax.plot(ref.in_tok, ref.out_tok, "r*", ms=12, label=ref.label)
        ax.set(xscale="log", yscale="log", xlabel="prompt tokens", title=s)
    np.atleast_1d(axes)[0].set_ylabel("output tokens")
    np.atleast_1d(axes)[-1].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run(traces: Path, out: Path, spec_path: Path = SPECS_DIR / "synthetic-1000x250.yaml") -> None:
    """Step 1 → lengths.csv · fig_lengths_cdf.png · fig_lengths_in_out.png (reference = measured workload)."""
    spec = WorkloadSpec.from_yaml(spec_path.read_text())
    c = spec.classes[0]
    ref = Reference(spec.name, int(c.first_tok.median), int(c.out_tok.median))
    lf = pl.scan_parquet(traces)
    table = length_table(lf)
    table.write_csv(out / "lengths.csv", float_precision=1)
    plot_cdf(lf, ref, out / "fig_lengths_cdf.png")
    plot_in_out(lf, ref, out / "fig_lengths_in_out.png")
    with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=0, tbl_hide_dataframe_shape=True):
        print(table)
    print(f"[analysis] lengths → {out}/lengths.csv, fig_lengths_cdf.png, fig_lengths_in_out.png")

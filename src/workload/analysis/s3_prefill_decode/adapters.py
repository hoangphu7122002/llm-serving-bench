"""F3 step 3 — prefill_decode.csv, fig_prefill_decode.png from data/traces/requests.parquet."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import polars as pl  # noqa: E402

from predict.adapters import load_gpu, load_model_spec  # noqa: E402
from predict.domain.hardware import GPU  # noqa: E402
from predict.domain.model_spec import ModelSpec  # noqa: E402
from workload.analysis.s2_classes.adapters import class_expr  # noqa: E402
from workload.analysis.s2_classes.domain import CLASSES  # noqa: E402
from workload.analysis.s3_prefill_decode.domain import (  # noqa: E402
    DECODE_BATCH,
    dominant,
    prefill_share,
    token_cost,
)

GPU_NAME, MODEL_NAME = "L4", "qwen3-4b"
HOUR = "hour_utc"  # ts is seconds since trace start; Azure starts at midnight UTC, so floor(ts/3600) mod 24


def class_costs(lf: pl.LazyFrame, model: ModelSpec, gpu: GPU) -> pl.DataFrame:
    """Per class: median prompt / output and the per-token GPU cost derived from them."""
    med = (
        lf.with_columns(class_expr())
        .group_by("class")
        .agg(pl.col("in_tok").median().alias("in_p50"), pl.col("out_tok").median().alias("out_p50"))
        .collect()
    )
    rows = []
    for c, i, o in med.iter_rows():
        tc = token_cost(model, gpu, i, o)
        rows.append((c, tc.prefill_s_per_tok, tc.decode_s_per_tok))
    return pl.DataFrame(rows, schema=["class", "prefill_s_per_tok", "decode_s_per_tok"], orient="row")


def hourly_sums(lf: pl.LazyFrame) -> pl.DataFrame:
    """Σ prompt and Σ output tokens per class × hour of day."""
    return (
        lf.with_columns(class_expr(), ((pl.col("ts") // 3600) % 24).cast(pl.Int32).alias(HOUR))
        .group_by("class", HOUR)
        .agg(
            pl.len().alias("requests"),
            pl.col("in_tok").sum().alias("prompt_tokens"),
            pl.col("out_tok").sum().alias("output_tokens"),
        )
        .collect()
    )


def with_shares(sums: pl.DataFrame, costs: pl.DataFrame) -> pl.DataFrame:
    """Add prefill GPU seconds, decode GPU seconds, and the prefill share by tokens and by GPU time."""
    df = sums.join(costs, on="class").with_columns(
        prefill_gpu_s=pl.col("prompt_tokens") * pl.col("prefill_s_per_tok"),
        decode_gpu_s=pl.col("output_tokens") * pl.col("decode_s_per_tok"),
    )
    return df.with_columns(
        prefill_token_share=pl.col("prompt_tokens") / (pl.col("prompt_tokens") + pl.col("output_tokens")),
        prefill_time_share=pl.col("prefill_gpu_s") / (pl.col("prefill_gpu_s") + pl.col("decode_gpu_s")),
    ).sort("class", HOUR)


def class_summary(df: pl.DataFrame) -> pl.DataFrame:
    """All-hours totals per class → which phase dominates by tokens and by GPU time."""
    t = df.group_by("class").agg(
        pl.col("prompt_tokens").sum(),
        pl.col("output_tokens").sum(),
        pl.col("prefill_gpu_s").sum(),
        pl.col("decode_gpu_s").sum(),
    )
    rows = []
    for r in t.sort("class").iter_rows(named=True):
        tok = prefill_share(r["prompt_tokens"], r["output_tokens"])
        gpu = prefill_share(r["prefill_gpu_s"], r["decode_gpu_s"])
        rows.append((r["class"], tok, dominant(tok), gpu, dominant(gpu)))
    return pl.DataFrame(
        rows,
        schema=["class", "prefill_token_share", "token_dominant", "prefill_time_share", "time_dominant"],
        orient="row",
    )


def plot(df: pl.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, col, title in zip(
        axes,
        ("prefill_token_share", "prefill_time_share"),
        ("by tokens (Σ prompt ÷ Σ all)", f"by GPU time ({GPU_NAME}, paper model, batch {DECODE_BATCH})"),
        strict=True,
    ):
        for c in CLASSES:
            s = df.filter(pl.col("class") == c).sort(HOUR)
            ax.plot(s[HOUR], s[col], marker="o", ms=3, label=c)
        ax.axhline(0.5, color="k", ls="--", lw=1)
        ax.set(xlabel="hour of day (UTC; ts mod 24 h)", title=f"Prefill share {title}", ylim=(0, 1.02))
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("prefill share (rest = decode)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run(traces: Path, out: Path) -> None:
    """Step 3 → prefill_decode.csv · fig_prefill_decode.png; prints the dominant phase per class."""
    lf = pl.scan_parquet(traces)
    gpu, model = load_gpu(GPU_NAME), load_model_spec(MODEL_NAME)
    costs = class_costs(lf, model, gpu)
    df = with_shares(hourly_sums(lf), costs)
    df.write_csv(out / "prefill_decode.csv", float_precision=6)
    plot(df, out / "fig_prefill_decode.png")
    with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=6, tbl_hide_dataframe_shape=True):
        print(f"per-token cost on {GPU_NAME}, {MODEL_NAME}, decode batch {DECODE_BATCH}:")
        print(costs.sort("class"))
    with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=3, tbl_hide_dataframe_shape=True):
        print(class_summary(df))
    print(f"[analysis] prefill_decode → {out}/prefill_decode.csv, fig_prefill_decode.png")

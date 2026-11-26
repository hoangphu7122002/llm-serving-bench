"""F3 step 2 — classes.csv, class_lengths.csv, fig_classes.png from data/traces/requests.parquet."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from workload.analysis.s2_classes.domain import (  # noqa: E402
    CLASSES,
    RAG_MAX_OUT,
    RAG_MIN_PROMPT,
    THRESHOLDS,
    agreement,
    kmeans,
)

KMEANS_SAMPLE = 1_000_000
KMEANS_SEED = 0


def class_expr(rag_min_prompt: int = RAG_MIN_PROMPT) -> pl.Expr:
    """Same rule as domain.classify, vectorised."""
    return (
        pl.when(pl.col("source") == "azure-code")
        .then(pl.lit("code"))
        .when((pl.col("in_tok") >= rag_min_prompt) & (pl.col("out_tok") <= RAG_MAX_OUT))
        .then(pl.lit("rag"))
        .otherwise(pl.lit("chat"))
        .alias("class")
    )


def shares(lf: pl.LazyFrame, rag_min_prompt: int = RAG_MIN_PROMPT) -> pl.DataFrame:
    """Share of each class per source, plus an 'all' row; each row sums to 1."""
    c = lf.with_columns(class_expr(rag_min_prompt)).group_by("source", "class").len().collect()
    overall = c.group_by("class").agg(pl.col("len").sum()).with_columns(source=pl.lit("all"))
    c = pl.concat([c, overall.select(c.columns)])
    c = c.with_columns(requests=pl.col("len").sum().over("source"))
    c = c.with_columns(share=pl.col("len") / pl.col("requests")).rename({"len": "count"})
    return c.select("source", "class", "count", "share").sort("source", "class")


def sensitivity(lf: pl.LazyFrame) -> pl.DataFrame:
    """Overall share per class for each prompt threshold (rag share is the one that moves)."""
    rows = []
    for t in THRESHOLDS:
        s = shares(lf, t).filter(pl.col("source") == "all").select("class", "share")
        rows.append(s.with_columns(prompt_threshold=pl.lit(t)))
    return (
        pl.concat(rows)
        .pivot(on="class", index="prompt_threshold", values="share")
        .fill_null(0.0)
        .sort("prompt_threshold")
    )


def length_table(lf: pl.LazyFrame) -> pl.DataFrame:
    """Median / p90 of prompt and output tokens per class."""
    return (
        lf.with_columns(class_expr())
        .group_by("class")
        .agg(
            pl.len().alias("requests"),
            pl.col("in_tok").median().alias("in_p50"),
            pl.col("in_tok").quantile(0.9).alias("in_p90"),
            pl.col("out_tok").median().alias("out_p50"),
            pl.col("out_tok").quantile(0.9).alias("out_p90"),
        )
        .sort("class")
        .collect()
    )


def kmeans_agreement(lf: pl.LazyFrame, n: int = KMEANS_SAMPLE, seed: int = KMEANS_SEED):
    """k-means (k=3) on (log in, log out) on a sample vs the rule → (agreement, sample, labels)."""
    df = lf.with_columns(class_expr()).select("source", "class", "in_tok", "out_tok").collect()
    df = df.sample(min(n, df.height), seed=seed)
    x = np.log1p(df.select("in_tok", "out_tok").to_numpy().astype(float))
    labels = kmeans(x, 3, seed=seed)
    rule = df["class"].replace_strict({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    return agreement(labels, rule), df, labels


def plot_classes(sample: pl.DataFrame, labels: np.ndarray, sh: pl.DataFrame, path: Path) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    srcs = sh["source"].unique().sort().to_list()
    bottom = np.zeros(len(srcs))
    for c in CLASSES:
        v = np.array(
            [sh.filter((pl.col("source") == s) & (pl.col("class") == c))["share"].sum() for s in srcs]
        )
        a.bar(srcs, v, bottom=bottom, label=c)
        bottom += v
    a.set(ylabel="share of requests", title="Class share per source")
    a.legend()
    a.tick_params(axis="x", rotation=20)
    s = sample.sample(min(100_000, sample.height), seed=0)
    for c in CLASSES:
        m = (s["class"] == c).to_numpy()
        b.scatter(s["in_tok"].to_numpy()[m] + 1, s["out_tok"].to_numpy()[m] + 1, s=1, alpha=0.3, label=c)
    b.axvline(RAG_MIN_PROMPT, color="k", ls="--", lw=1)
    b.axhline(RAG_MAX_OUT, color="k", ls="--", lw=1)
    b.set(
        xscale="log", yscale="log", xlabel="prompt tokens", ylabel="output tokens", title="Rule on (in, out)"
    )
    b.legend(markerscale=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run(traces: Path, out: Path) -> None:
    """Step 2 → classes.csv · class_lengths.csv · fig_classes.png + prints sensitivity, agreement."""
    lf = pl.scan_parquet(traces)
    sh = shares(lf)
    lt = length_table(lf)
    sens = sensitivity(lf)
    agree, sample, labels = kmeans_agreement(lf)
    sh.write_csv(out / "classes.csv", float_precision=4)
    lt.write_csv(out / "class_lengths.csv", float_precision=1)
    plot_classes(sample, labels, sh, out / "fig_classes.png")
    with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=4, tbl_hide_dataframe_shape=True):
        print(sh, lt, sep="\n")
        print("sensitivity (overall share by prompt threshold):")
        print(sens)
    print(
        f"[analysis] k-means k=3 (seed={KMEANS_SEED}, sample={KMEANS_SAMPLE}) agrees with rule: {agree:.1%}"
    )
    print(f"[analysis] classes → {out}/classes.csv, class_lengths.csv, fig_classes.png")

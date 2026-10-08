"""F3 step 5 — sessions.csv + fig_sessions.png from the BurstGPT rows that carry a session_id."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from workload.analysis.s5_sessions.domain import reusable_share, reusable_tokens, session_turns  # noqa: E402

CAP = 20  # turn counts / turn numbers ≥ CAP are pooled in one "CAP+" row


def with_turns(lf: pl.LazyFrame) -> pl.DataFrame:
    """Session rows sorted by (session, ts) + `turn` (1-based) + `reusable` (tokens repeated from turn-1)."""
    df = (
        lf.filter(pl.col("session_id").is_not_null())
        .select("session_id", "ts", "in_tok", "out_tok")
        .collect()
    )
    order, turn = session_turns(df["session_id"].to_numpy(), df["ts"].to_numpy())
    df = df[order.tolist()]
    reuse = reusable_tokens(turn, df["in_tok"].to_numpy(), df["out_tok"].to_numpy())
    return df.with_columns(turn=pl.Series(turn), reusable=pl.Series(reuse))


def sessions_table(df: pl.DataFrame) -> pl.DataFrame:
    """Long table: turns_per_session (distribution) · per_turn (prompt growth, reuse) · overall."""
    n = df.group_by("session_id").agg(turns=pl.len().clip(upper_bound=CAP))
    dist = n.group_by("turns").agg(sessions=pl.len()).sort("turns")
    total = dist["sessions"].sum()
    dist = dist.select(
        section=pl.lit("turns_per_session"),
        turn=pl.col("turns"),
        sessions=pl.col("sessions"),
        requests=pl.lit(None, pl.UInt32),
        mean_in_tok=pl.lit(None, pl.Float64),
        reusable_share=pl.lit(None, pl.Float64),
        cum_share=pl.col("sessions").cum_sum() / total,
    )
    per = (
        df.with_columns(turn=pl.col("turn").clip(upper_bound=CAP))
        .group_by("turn")
        .agg(
            sessions=pl.col("session_id").n_unique(),
            requests=pl.len(),
            mean_in_tok=pl.col("in_tok").mean(),
            reusable_share=pl.col("reusable").sum() / pl.col("in_tok").sum(),
        )
        .sort("turn")
        .select(
            section=pl.lit("per_turn"),
            turn="turn",
            sessions="sessions",
            requests="requests",
            mean_in_tok="mean_in_tok",
            reusable_share="reusable_share",
            cum_share=pl.lit(None, pl.Float64),
        )
    )
    overall = pl.DataFrame(
        {
            "section": ["overall"],
            "turn": [None],
            "sessions": [df["session_id"].n_unique()],
            "requests": [df.height],
            "mean_in_tok": [df["in_tok"].mean()],
            "reusable_share": [reusable_share(df["reusable"].to_numpy(), df["in_tok"].to_numpy())],
            "cum_share": [None],
        },
        schema=per.schema,
    )
    return pl.concat([dist.cast(per.schema), per, overall])


def plot_sessions(table: pl.DataFrame, path: Path) -> None:
    d = table.filter(pl.col("section") == "turns_per_session")
    p = table.filter(pl.col("section") == "per_turn")
    over = table.filter(pl.col("section") == "overall")["reusable_share"][0]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    ax = axes[0]
    ax.bar(d["turn"].to_numpy(), d["sessions"].to_numpy(), color="C0")
    ax.set(yscale="log", xlabel=f"turns per session ({CAP} = {CAP}+)", ylabel="sessions")
    ax.set_title("Turns per session")
    ax2 = ax.twinx()
    ax2.plot(d["turn"].to_numpy(), d["cum_share"].to_numpy(), "r.-")
    ax2.set_ylabel("cumulative share", color="r")
    axes[1].plot(p["turn"].to_numpy(), p["mean_in_tok"].to_numpy(), "o-")
    axes[1].set(xlabel=f"turn number ({CAP} = {CAP}+)", ylabel="mean prompt tokens")
    axes[1].set_title("Prompt growth per turn")
    axes[2].plot(p["turn"].to_numpy(), p["reusable_share"].to_numpy(), "o-")
    axes[2].axhline(over, color="k", ls="--", lw=1, label=f"overall {over:.0%}")
    axes[2].set(
        xlabel=f"turn number ({CAP} = {CAP}+)",
        ylabel="reusable share of prompt",
        ylim=(0, 1),
        title="Prefix-cache potential",
    )
    axes[2].legend()
    for a in axes:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run(traces: Path, out: Path) -> None:
    """Step 5 → sessions.csv · fig_sessions.png (BurstGPT only: the only source with session ids)."""
    df = with_turns(pl.scan_parquet(traces))
    table = sessions_table(df)
    table.write_csv(out / "sessions.csv", float_precision=4)
    plot_sessions(table, out / "fig_sessions.png")
    turns = np.bincount(df.group_by("session_id").agg(n=pl.len())["n"].to_numpy())
    with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=3, tbl_hide_dataframe_shape=True):
        print(table)
    print(f"[analysis] sessions: {turns.sum()} sessions → {out}/sessions.csv, fig_sessions.png")

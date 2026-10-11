"""Session report: read a GPU session directory, draw the probe figure, write report/report.md."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import polars as pl  # noqa: E402

from report.domain import (  # noqa: E402
    cache_rows,
    capacity_rows,
    confirm_rows,
    gate_rows,
    lag_warnings,
    level_rows,
    md_table,
    search_rows,
    validation_verdict,
)

PROBE_COLS = [
    "variant",
    "concurrency",
    "status",
    "n",
    "ttft_p90_ms",
    "tpot_p50_ms",
    "tpot_p90_ms",
    "itl_p99_ms",
    "stall_pct",
    "att_standard",
]
PANELS = [
    ("tpot_p50_ms", "TPOT p50 (ms)"),
    ("itl_p99_ms", "ITL p99 (ms)"),
    ("att_standard", "standard attainment"),
]


def _json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def probe_figure(df: pl.DataFrame, path: Path) -> None:
    """One panel per metric, one line per variant, x = concurrency."""
    panels = [(c, t) for c, t in PANELS if c in df.columns]
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 3.6))
    for ax, (col, title) in zip(axes if len(panels) > 1 else [axes], panels, strict=True):
        for v in sorted(df["variant"].unique()):
            d = df.filter((pl.col("variant") == v) & pl.col(col).is_not_null()).sort("concurrency")
            ax.plot(d["concurrency"], d[col], marker="o", label=v)
        ax.set(xscale="log", xlabel="C (requests in flight)", title=title)
        ticks = sorted(df["concurrency"].unique().to_list())
        ax.set_xticks(ticks, labels=[str(t) for t in ticks])
        if col == "att_standard":
            ax.axhline(0.9, color="k", ls="--", lw=1)
        ax.grid(alpha=0.3)
    axes[-1].legend(fontsize=7) if len(panels) > 1 else axes.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _cache_run(run_dir: Path) -> dict:
    """The (single, fixed) level of a cache run: its JSON + TTFT of every successful request in the window."""
    level = sorted(run_dir.glob("levels/U=*.json"))[-1]
    out = {"level": json.loads(level.read_text()), "ttft_s": [], "ttft_followup_s": []}
    timing = level.with_suffix(".parquet")
    if timing.exists():
        df = (
            pl.read_parquet(timing)
            .filter((pl.col("status") == "ok") & (pl.col("token_times").list.len() > 0))
            .with_columns((pl.col("token_times").list.first() - pl.col("t_send")).alias("ttft"))
        )
        out["ttft_s"] = df["ttft"].to_list()
        out["ttft_followup_s"] = df.filter(pl.col("turn") >= 1)["ttft"].to_list()
    return out


def _validation_section(vdir: Path) -> list[str]:
    """Validation run: one fixed U, several levels, or a find-the-maximum search (bracket, capacity)."""
    levels = [json.loads(p.read_text()) for p in vdir.glob("levels/U=*.json")] if vdir.exists() else []
    levels.sort(key=lambda lv: lv["users"])
    meta = _json(vdir / "metadata.json") or {}
    searched = "bracket" in meta
    if not levels:
        return ["## Validation: not run"]
    if len(levels) == 1 and not searched:
        v = levels[0]
        return [
            f"## Validation: U = {v['users']} with real think time",
            validation_verdict(v["attainment"]),
            *lag_warnings(levels),
        ]
    reused = meta.get("reused_levels") or {}
    head, rows = level_rows(levels, reused)
    title = "Capacity search" if searched else "Validation"
    out = [
        f"## {title}: {len(rows)} levels (U = {rows[0][0]}..{rows[-1][0]}), real think time",
        "attainment = share of requests meeting the tier's SLO (pass ≥ 0.90)",
        md_table(head, rows),
    ]
    if searched:
        status = meta.get("status", "?")
        line = f"status: {status}"
        if meta.get("stop_reason"):
            line += f" — search stopped early ({meta['stop_reason']}); the bracket is the last word"
        out.append(line)
        out.append(md_table(*search_rows(meta)))
        if reused:
            out.append(
                f"reused from an earlier run (not measured here): U = {', '.join(sorted(reused, key=int))}"
            )
        if meta.get("confirm"):
            out += [
                "### Confirm (final passing U measured again, other seed)",
                md_table(*confirm_rows(meta["confirm"])),
            ]
    out += lag_warnings(levels)
    return out


def build_report(session: Path) -> Path:
    """Write <session>/report/report.md (+ fig_probe.png) from whatever steps finished; return its path."""
    out = session / "report"
    out.mkdir(exist_ok=True)
    parts = [f"# GPU session {session.name}"]
    git = session / "git-log.txt"
    if git.exists():
        parts.append(f"Code: `{git.read_text().split()[1][:7]}`")

    steps = session / "steps.txt"
    if steps.exists():  # session 4: one line per step (status, seconds); the last run of each step wins
        last = {line.split()[0]: line for line in steps.read_text().splitlines() if line.strip()}
        parts += ["## Steps", "```\n" + "\n".join(last.values()) + "\n```"]

    pre = _json(session / "preflight.json")
    if pre:
        flags = [[k, pre.get(k)] for k in ("int4_ok", "hicache_ok", "generate_ok")]
        parts += ["## Preflight", md_table(["check", "ok"], flags)]
        if pre.get("errors"):
            parts.append("\n".join(f"- {e.splitlines()[0][:200]}" for e in pre["errors"]))

    probe = session / "probe" / "probe.parquet"
    if probe.exists():
        df = pl.read_parquet(probe).sort("variant", "concurrency")
        cols = [c for c in PROBE_COLS if c in df.columns]
        parts += ["## Probe (F6)", md_table(cols, df.select(cols).rows()), "![probe](fig_probe.png)"]
        probe_figure(
            df.filter(pl.col("status") == "ok") if "status" in df.columns else df, out / "fig_probe.png"
        )
    else:
        parts.append("## Probe (F6): not run")

    winner = _json(session / "probe" / "winner.json")
    if winner:
        rank = [
            [r["variant"], r["score"], r.get("mean_att"), len(r["engine_flags"])] for r in winner["ranking"]
        ]
        parts += [
            f"## Winner: `{winner['variant']}` (C = {winner['score']})",
            winner["reason"],
            md_table(["variant", "score C", "mean attainment", "flags"], rank),
        ]
        if winner.get("only") is not None:
            parts.append(f"Allowed to win (quality gate): {', '.join(winner['only']) or 'none'}")

    quality = _json(session / "quality.json")
    if quality:
        q = [[k, quality[k]["mean_kl"], quality[k]["top1_agree"]] for k in ("noise", "kl") if k in quality]
        if quality.get("ok") is False:  # the step failed (e.g. OOM): nothing was compared
            err = str(quality.get("error", "")).replace("\\n", "\n").strip().splitlines()
            why = [x for x in err if "Error:" in x] or err  # the exception line, not the stack's last line
            verdict = f"not measured — the step failed: {why[-1].strip()[:200] if why else 'unknown error'}"
        elif quality.get("within_noise"):
            verdict = "FP8 within noise → used in F8"
        else:
            verdict = "FP8 NOT within noise"
        parts += ["## Quality (F7)", verdict, md_table(["check", "mean KL", "top-1 agreement"], q)]
    elif (session / "report" / "quality.md").exists():  # session 4: the quality pack + its gate
        table = (session / "report" / "quality.md").read_text().split("\n\n", 1)[-1]
        parts += ["## Quality pack (vs bf16)", table.strip()]
        gate = _json(session / "quality_gate.json")
        if gate:
            parts += ["### Gate", md_table(["label", "gate", "reasons"], gate_rows(gate))]
    else:
        parts.append("## Quality (F7): not run")

    caps = {
        p.parent.name.removeprefix("capacity-"): _json(p)
        for p in sorted(session.glob("capacity-*/capacity.json"))
    }
    if caps:
        rows = capacity_rows(caps)
        keys = ["config", "tier", "c_max", "r_mean_s", "users", "users_median_z"]
        parts += [
            "## Capacity (F8)",
            "users = C·(R + Z̄)/R with Z̄ = mean think time (median as a sensitivity)",
            md_table(keys, [[r[k] for k in keys] for r in rows]),
        ]
    else:
        parts.append("## Capacity (F8): not run")

    parts += _validation_section(session / "validate")

    runs = {p.name: _cache_run(p) for p in sorted(session.glob("cache-*")) if list(p.glob("levels/U=*.json"))}
    if runs:
        keys = list(cache_rows(runs)[0])
        parts += [
            "## Prefix cache / HiCache (F9 + F25): same U, real think time",
            "prefix_hit = share of prompt tokens served from the cache; follow-up = turns ≥ 2",
            md_table(keys, [[r[k] for k in keys] for r in cache_rows(runs)]),
        ]
    elif (session / "configs" / "cache-on.yaml").exists():
        parts.append("## Prefix cache / HiCache: not run")

    path = out / "report.md"
    path.write_text("\n\n".join(parts) + "\n")
    return path

"""F3 step 7 — write workloads/specs/assistant-mix.yaml from the step outputs; validate against the traces."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import polars as pl

from shared.paths import SPECS_DIR
from workload.analysis.s2_classes.adapters import class_expr
from workload.analysis.s7_export_spec.domain import (
    ks_statistic,
    render_yaml,
    session_shares,
    tune_pause,
    turn_stats,
)
from workload.spec.domain.spec import WorkloadSpec

KS_SAMPLE = 200_000  # per class: enough for a stable KS, light on RAM
SEED = 0
CLASSES = ("chat", "rag", "code")


def trace_inputs(out: Path) -> dict:
    """Read what steps 2 / 5 / 6 wrote."""
    cl = pl.read_csv(out / "classes.csv").filter(pl.col("source") == "all")
    ln = pl.read_csv(out / "class_lengths.csv")
    ss = pl.read_csv(out / "sessions.csv").filter(pl.col("section") == "turns_per_session")
    tt = pl.read_csv(out / "think_time.csv").filter(pl.col("group") == "all").row(0, named=True)
    return {
        "request_share": dict(zip(cl["class"], cl["share"], strict=True)),
        "lengths": {r["class"]: r for r in ln.iter_rows(named=True)},
        "turns": turn_stats(ss["turn"].to_numpy(), ss["sessions"].to_numpy()),
        "z_median": tt["z_median_s"],
        "z_p90": tt["z_p90_s"],
    }


def trace_lengths(traces: Path) -> dict[str, dict[str, np.ndarray]]:
    """Per class: p99.9 caps (full data) and a random sample of in / out tokens (for KS)."""
    lf = pl.scan_parquet(traces).select(class_expr().alias("class"), "in_tok", "out_tok")
    caps = (
        lf.group_by("class")
        .agg(
            pl.col("in_tok").quantile(0.999).alias("in_cap"),
            pl.col("out_tok").quantile(0.999).alias("out_cap"),
        )
        .collect()
    )
    out = {}
    for r in caps.iter_rows(named=True):
        df = lf.filter(pl.col("class") == r["class"]).select("in_tok", "out_tok").collect()
        df = df.sample(min(KS_SAMPLE, df.height), seed=SEED)
        out[r["class"]] = {
            "in_tok": df["in_tok"].to_numpy(),
            "out_tok": df["out_tok"].to_numpy(),
            "in_cap": r["in_cap"],
            "out_cap": r["out_cap"],
        }
    return out


def model_z(spec: WorkloadSpec, cls: str, n: int, seed: int = SEED) -> np.ndarray:
    """Think time the spec's model gives after a `cls` answer: read it + type the next message + pause."""
    c = next(c for c in spec.classes if c.name == cls)
    rng = random.Random(seed)
    return np.array([spec.think.seconds(c.out_tok.sample(rng), c.followup_tok.sample(rng)) for _ in range(n)])


def validate(spec: WorkloadSpec, data: dict, z_trace: tuple[float, float]) -> pl.DataFrame:
    """KS per class × measure (spec samples vs trace), plus the think-time median / p90 gap."""
    rng = random.Random(SEED)
    rows = []
    for c in spec.classes:
        n = len(data[c.name]["in_tok"])
        gen = {
            "in_tok": np.array([c.first_tok.sample(rng) for _ in range(n)]),
            "out_tok": np.array([c.out_tok.sample(rng) for _ in range(n)]),
        }
        for m in ("in_tok", "out_tok"):
            t = data[c.name][m]
            rows.append(
                {
                    "class": c.name,
                    "measure": m,
                    "n": n,
                    "ks": ks_statistic(gen[m], t),
                    "trace_p50": float(np.median(t)),
                    "spec_p50": float(np.median(gen[m])),
                    "trace_p90": float(np.quantile(t, 0.9)),
                    "spec_p90": float(np.quantile(gen[m], 0.9)),
                }
            )
    z = model_z(spec, "chat", 50_000)
    rows.append(
        {
            "class": "chat",
            "measure": "think_z_s",
            "n": len(z),
            "ks": None,  # the trace gives only median / p90 of Z, not the sample
            "trace_p50": z_trace[0],
            "spec_p50": float(np.median(z)),
            "trace_p90": z_trace[1],
            "spec_p90": float(np.quantile(z, 0.9)),
        }
    )
    return pl.DataFrame(rows, schema_overrides={"ks": pl.Float64})


def run(traces: Path, out: Path, spec_path: Path = SPECS_DIR / "assistant-mix.yaml") -> None:
    """Step 7 → assistant-mix.yaml (updated) · validation.csv."""
    inp = trace_inputs(out)
    data = trace_lengths(traces)
    mean_turns = {"chat": inp["turns"]["mean"], "rag": 1.0, "code": 1.0}  # azure rows are single requests
    shares = session_shares(inp["request_share"], mean_turns)
    lengths = {
        c: {
            "in_p50": inp["lengths"][c]["in_p50"],
            "in_p90": inp["lengths"][c]["in_p90"],
            "in_cap": data[c]["in_cap"],
            "out_p50": inp["lengths"][c]["out_p50"],
            "out_p90": inp["lengths"][c]["out_p90"],
            "out_cap": data[c]["out_cap"],
        }
        for c in CLASSES
    }
    note = (
        "# Shares: request shares (s2) ÷ mean turns (chat from s5, rag/code 1), normalised. Turns: s5.\n"
        "# pause_s tuned so the modelled median think time = trace (s6).\n"
        "# followup_tok: placeholder (not in traces)."
    )
    # pass 1 with pause 0 gives the model's own read + type time; tune the pause on it
    text = render_yaml(shares, lengths, inp["turns"], 0.0, note)
    base = model_z(WorkloadSpec.from_yaml(text), "chat", 50_000)
    pause = tune_pause(base, inp["z_median"])
    text = render_yaml(shares, lengths, inp["turns"], pause, note)
    spec = WorkloadSpec.from_yaml(text)  # must load
    spec_path.write_text(text)
    table = validate(spec, data, (inp["z_median"], inp["z_p90"]))
    table.write_csv(out / "validation.csv", float_precision=4)
    print(text)
    with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=3, tbl_hide_dataframe_shape=True):
        print(table)
    print(f"[analysis] export_spec → {spec_path}, {out}/validation.csv")

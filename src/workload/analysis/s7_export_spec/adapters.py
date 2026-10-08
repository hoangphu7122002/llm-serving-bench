"""F3 step 7 — write workloads/specs/assistant-mix.yaml from the step outputs; validate against the traces."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import polars as pl

from shared.paths import SPECS_DIR
from workload.analysis.s2_classes.adapters import class_expr
from workload.analysis.s6_think_time.domain import MAX_GAP_S
from workload.analysis.s7_export_spec.domain import (
    fit_truncated_lognormal,
    ks_statistic,
    render_yaml,
    request_mix,
    session_shares,
    spec_mean_turns,
    turn_stats,
)
from workload.spec.domain.spec import WorkloadSpec

KS_SAMPLE = 200_000  # per class: enough for a stable KS, light on RAM
SEED = 0
CLASSES = ("chat", "rag", "code")
CHAT_RAG_SOURCE = "azure-conv"  # chat : rag split and their lengths (the pooled mix only reflects row counts)
CLASS_SOURCE = {"chat": "azure-conv", "rag": "azure-conv", "code": "azure-code"}
CODE_SHARE = 0.10  # ASSUMPTION: the traces say nothing about how much code an internal assistant gets
VARIANTS = {"assistant-mix": CODE_SHARE, "assistant-mix-code0": 0.0, "assistant-mix-code30": 0.30}


def trace_inputs(out: Path) -> dict:
    """Read what steps 2 / 5 / 6 wrote."""
    cl = pl.read_csv(out / "classes.csv").filter(pl.col("source") == CHAT_RAG_SOURCE)
    ss = pl.read_csv(out / "sessions.csv").filter(pl.col("section") == "turns_per_session")
    tt = pl.read_csv(out / "think_time.csv").filter(pl.col("group") == "all").row(0, named=True)
    return {
        "chat_rag": dict(zip(cl["class"], cl["share"], strict=True)),
        "turns": turn_stats(ss["turn"].to_numpy(), ss["sessions"].to_numpy()),
        "z_median": tt["z_median_s"],
        "z_p90": tt["z_p90_s"],
    }


def trace_lengths(traces: Path) -> dict[str, dict]:
    """Per class, from its own source (chat/rag: azure-conv, code: azure-code): p50, p90, p99.9, KS sample."""
    lf = pl.scan_parquet(traces).select("source", class_expr().alias("class"), "in_tok", "out_tok")
    out = {}
    for c in CLASSES:
        df = lf.filter((pl.col("source") == CLASS_SOURCE[c]) & (pl.col("class") == c)).collect()
        out[c] = {
            **{
                f"{m}_{k}": float(df[f"{m}_tok"].quantile(p))
                for m in ("in", "out")
                for k, p in (("p50", 0.5), ("p90", 0.9), ("cap", 0.999))
            },
        }
        smp = df.sample(min(KS_SAMPLE, df.height), seed=SEED)
        out[c]["in_tok"], out[c]["out_tok"] = smp["in_tok"].to_numpy(), smp["out_tok"].to_numpy()
    return out


def model_z(spec: WorkloadSpec, cls: str, n: int, seed: int = SEED) -> np.ndarray:
    """Think time the spec gives after a `cls` answer (lognormal spec: independent of the class)."""
    c = next(c for c in spec.classes if c.name == cls)
    rng = random.Random(seed)
    return np.array(
        [spec.think.seconds(c.out_tok.sample(rng), c.followup_tok.sample(rng), rng) for _ in range(n)]
    )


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


def run(traces: Path, out: Path, specs_dir: Path = SPECS_DIR) -> None:
    """Step 7 → assistant-mix{,-code0,-code30}.yaml · validation.csv (for the main spec)."""
    inp = trace_inputs(out)
    data = trace_lengths(traces)
    keys = ("in_p50", "in_p90", "in_cap", "out_p50", "out_p90", "out_cap")
    lengths = {c: {k: data[c][k] for k in keys} for c in CLASSES}
    # session share ∝ request share ÷ mean turns. Chat: the mean the spec GENERATES (lognormal fit of s5),
    # so the simulated request mix hits the target; rag / code: `turns: 1` (azure rows are single requests)
    mean_turns = {"chat": spec_mean_turns(inp["turns"]), "rag": 1.0, "code": 1.0}
    # the trace drops gaps > MAX_GAP_S (a new visit): fit the lognormal so its TRUNCATION matches s6
    think = (*fit_truncated_lognormal(inp["z_median"], inp["z_p90"], MAX_GAP_S), MAX_GAP_S)
    for name, code in VARIANTS.items():
        req = request_mix(code, inp["chat_rag"])
        shares = session_shares(req, mean_turns)
        mt, mt_trace = mean_turns["chat"], inp["turns"]["mean"]
        note = "\n".join(
            [
                f"# Request mix: chat {req['chat']:.1%} / rag {req['rag']:.1%} / code {req['code']:.1%}.",
                "# chat:rag = azure-conv (s2). Code share is an ASSUMPTION:",
                f"# no trace says how much code an assistant gets ({code:.0%} here).",
                f"# share = SESSION share = request share / mean turns (chat {mt:.2f} from the turns fit,",
                f"# trace mean {mt_trace:.2f} from s5; rag, code: turns 1).",
                "# Lengths: chat, rag from azure-conv; code from azure-code. Turns: s5.",
                "# followup_tok: placeholder (not in traces).",
                f"# think: lognormal truncated at {MAX_GAP_S:.0f} s (longer gaps = a new visit in s6);",
                f"# median_s / p90_s fitted so the TRUNCATED Z has s6's median {inp['z_median']:.0f} s /",
                f"# p90 {inp['z_p90']:.0f} s (mean ≈ the trace mean, as Little's law needs).",
            ]
        )
        text = render_yaml(shares, lengths, inp["turns"], think, note)
        spec = WorkloadSpec.from_yaml(text)  # must load
        (specs_dir / f"{name}.yaml").write_text(text)
        print(f"{name}: request mix {req} → session mix { {c: round(v, 4) for c, v in shares.items()} }")
        if name == "assistant-mix":
            print(text)
            main = spec
    table = validate(main, data, (inp["z_median"], inp["z_p90"]))
    table.write_csv(out / "validation.csv", float_precision=4)
    with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=3, tbl_hide_dataframe_shape=True):
        print(table)
    print(f"[analysis] export_spec → {specs_dir}/assistant-mix*.yaml, {out}/validation.csv")

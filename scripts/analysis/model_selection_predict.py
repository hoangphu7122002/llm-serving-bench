"""PREDICTED fit and capacity of candidate LLMs on one L4 (FP8 weights + FP8 KV), CPU only (note 27).

    uv run python scripts/analysis/model_selection_predict.py [--tiers strict,standard,relaxed] [--only <hf id>]

Inputs: each candidate's config.json (fetched from the Hub by shared.hf, cached; no weights) and its parameter
count (Hugging Face safetensors metadata, read 2026-10-15, written in CANDIDATES below). Output: one row per model:
FP8 weights, KV bytes per token at 16k, KV + state of one 16k request, max concurrent 16k requests in 90 % of the
L4, batch-1 decode tok/s (datasheet roofline and calibrated), a 4k prompt's prefill, and users at >= 0.90 attainment
per SLO tier from the calibrated engine simulator of note 12 (prefill eff 0.169, +7.8 ms per decode step, chunk 256).

Hybrid attention is counted layer by layer: full attention grows with the context, sliding-window layers hold at
most `sliding_window` tokens, linear-attention layers (Gated DeltaNet) hold a fixed fp32 state, Gemma-4 KV-shared
layers hold nothing. Everything here is a PREDICTION; the only measured anchors are in note 27 §4.
"""

# ruff: noqa: E501  (report-printing script: wide table lines)
from __future__ import annotations

import argparse
import random
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from predict.adapters import load_gpu  # noqa: E402
from predict.domain.capacity import decode_step_s, prefill_s  # noqa: E402
from predict.domain.engine_sim import SimRequest, attainment, simulate  # noqa: E402
from predict.domain.model_spec import ModelSpec  # noqa: E402
from shared.config import load_slos  # noqa: E402
from shared.hf import fetch_config  # noqa: E402
from workload.spec.domain.sampler import sample_session  # noqa: E402
from workload.spec.domain.spec import WorkloadSpec  # noqa: E402

PREFILL_EFF, DECODE_OVERHEAD_S = 0.169, 0.0078  # measured on the L4 (note 12)
MEM_FRACTION = 0.9
CTX = 16_384  # the context requirement (note 27 §1)
THINK_S = 351.5  # mean think time of the assistant-mix spec (note 12)
CYCLE_S = THINK_S + 3.0
SENT_PROMPT, SENT_ANSWER = 2004, 96  # mean lengths actually sent in run 8a (note 12): the calibration anchor
PASS = 0.90
KV_BYTES = 1  # FP8 KV

# hf id -> (total parameters from the safetensors metadata, parameters computed per token or None = all).
# Gemma-4 E-models: the card gives "effective" parameters (per-layer embeddings are lookups, not matmuls).
CANDIDATES: dict[str, tuple[int, float | None]] = {
    "Qwen/Qwen3-4B-Instruct-2507": (4_022_468_096, None),
    "Qwen/Qwen3.5-2B": (2_274_069_824, None),
    "Qwen/Qwen3.5-4B": (4_659_865_088, None),
    "Qwen/Qwen3.5-9B": (9_653_104_368, None),
    "google/gemma-4-E2B-it": (5_123_178_051, 2.3e9),
    "google/gemma-4-E4B-it": (7_996_156_490, 4.5e9),
    "google/gemma-4-12B-it": (11_959_730_224, None),
    "mistralai/Ministral-3-3B-Instruct-2512": (3_849_090_048, None),
    "mistralai/Ministral-3-8B-Instruct-2512": (8_918_026_240, None),
    "mistralai/Ministral-3-14B-Instruct-2512": (13_945_031_680, None),
    "ibm-granite/granite-4.1-3b": (3_402_836_480, None),
    "ibm-granite/granite-4.1-8b": (8_791_592_960, None),
    "ibm-granite/granite-4.2-3b": (3_659_737_600, None),
    "ibm-granite/granite-4.2-8b": (8_791_592_960, None),
}


@dataclass(frozen=True)
class HybridSpec(ModelSpec):
    """ModelSpec with a given KV-per-token (hybrid attention) and a given per-token compute parameter count."""

    kv_tok: float = 0.0
    compute_params: float = 0.0

    @property
    def kv_bytes_per_token(self) -> float:
        return self.kv_tok

    @property
    def active_params(self) -> float:
        return self.compute_params or self.params

    def weight_bytes_read(self, tokens: int) -> float:
        return (self.compute_params or self.params) * self.weight_bytes


def request_bytes(c: dict, ctx: int) -> tuple[float, str]:
    """KV + recurrent state one request of `ctx` tokens holds (FP8 KV), and how it was counted."""
    layers = c["num_hidden_layers"]
    kvh = c["num_key_value_heads"]
    hd = c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"]
    types = c.get("layer_types") or ["full_attention"] * layers
    shared = c.get("num_kv_shared_layers") or 0
    total, n = 0.0, {"full": 0, "swa": 0, "linear": 0}
    for t in types[: layers - shared]:
        if t == "full_attention":
            n["full"] += 1
            tensors = 1 if c.get("attention_k_eq_v") else 2
            total += (
                tensors
                * (c.get("num_global_key_value_heads") or kvh)
                * (c.get("global_head_dim") or hd)
                * KV_BYTES
                * ctx
            )
        elif t == "sliding_attention":
            n["swa"] += 1
            total += 2 * kvh * hd * KV_BYTES * min(ctx, c["sliding_window"])
        elif t == "linear_attention":
            n["linear"] += 1
            total += c["linear_num_value_heads"] * c["linear_key_head_dim"] * c["linear_value_head_dim"] * 4
    how = f"{n['full']} full"
    how += f" + {n['swa']} SWA {c['sliding_window']}" if n["swa"] else ""
    how += f" + {n['linear']} linear" if n["linear"] else ""
    how += f" ({shared} KV-shared)" if shared else ""
    return total, how


def request_pool(n_sessions: int = 4000, seed: int = 7) -> list[tuple[str, int, int]]:
    """(class, prompt, answer) of every turn of sampled assistant-mix sessions, rescaled to the sent means."""
    spec = WorkloadSpec.from_yaml((ROOT / "workloads/specs/assistant-mix.yaml").read_text())
    rng = random.Random(seed)
    raw = [
        (s.class_name, t.context_tok, max(1, t.out_tok))
        for s in (sample_session(spec, rng) for _ in range(n_sessions))
        for t in s.turns
    ]
    mi = sum(x[1] for x in raw) / len(raw)
    mo = sum(x[2] for x in raw) / len(raw)
    return [(k, max(1, round(i * SENT_PROMPT / mi)), max(1, round(o * SENT_ANSWER / mo))) for k, i, o in raw]


def attainment_at(model, gpu, pool, users: float, slo, seeds=(1, 2), horizon_s=1200, warm_s=200) -> float:
    out = []
    for seed in seeds:
        rng = random.Random(seed)
        rate, t, reqs = users / CYCLE_S, 0.0, []
        while (t := t + rng.expovariate(rate)) <= horizon_s:
            k, i, o = rng.choice(pool)
            reqs.append(SimRequest(t, i, o, k))
        res = simulate(reqs, model, gpu)
        keep = [(q, r) for q, r in zip(reqs, res, strict=True) if q.t_arrive >= warm_s]
        out.append(attainment([q for q, _ in keep], [r for _, r in keep], slo))
    return sum(out) / len(out)


def users_at_slo(model, gpu, pool, slo, lo: float = 25, cap: float = 20_000) -> str:
    """Largest U with simulated attainment >= 0.90 (doubling, then 6 bisection steps)."""
    if attainment_at(model, gpu, pool, lo, slo) < PASS:
        return f"<{lo:.0f}"
    hi = lo * 2
    while attainment_at(model, gpu, pool, hi, slo) >= PASS:
        lo, hi = hi, hi * 2
        if hi > cap:
            return f">{lo:.0f}"
    for _ in range(6):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if attainment_at(model, gpu, pool, mid, slo) >= PASS else (lo, mid)
    return f"{(lo + hi) / 2:.0f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tiers", default="strict,standard,relaxed")
    ap.add_argument("--only", help="one hf id from CANDIDATES")
    a = ap.parse_args()
    slos = {s.name: s for s in load_slos()[0]}
    tiers = a.tiers.split(",")
    datasheet = load_gpu("L4")
    gpu = datasheet.calibrated(PREFILL_EFF, DECODE_OVERHEAD_S)
    pool = request_pool()
    ctx_mean = int(sum(x[1] for x in pool) / len(pool) + sum(x[2] for x in pool) / len(pool) / 2)
    print(
        f"L4, FP8 weights + FP8 KV, {MEM_FRACTION:.0%} of memory; pool {len(pool)} requests, mean context {ctx_mean} -- PREDICTED"
    )
    print(
        "model | weights GB | KV KiB/tok @16k | one 16k request MiB | max 16k requests | layers counted | tok/s batch 1 (datasheet / calibrated) | 4k prefill s | "
        + " | ".join(f"users {t}" for t in tiers)
    )
    for hf_id, (params, compute) in CANDIDATES.items():
        if a.only and hf_id != a.only:
            continue
        cfg = fetch_config(hf_id)
        c = cfg.get("text_config", cfg)
        b16, how = request_bytes(c, CTX)
        bmean, _ = request_bytes(c, ctx_mean)
        m = HybridSpec(
            params=params,
            layers=c["num_hidden_layers"],
            kv_heads=1,
            head_dim=1,
            weight_bytes=1,
            kv_bytes=1,
            hidden=c["hidden_size"],
            kv_tok=bmean / ctx_mean,
            compute_params=compute or 0,
        )
        free = gpu.mem_bytes * MEM_FRACTION - params
        max_req = int(free // b16) if free > 0 else 0
        tps = f"{1 / decode_step_s(m, datasheet, 1, 2000):.0f} / {1 / decode_step_s(m, gpu, 1, 2000):.0f}"
        users = [users_at_slo(m, gpu, pool, slos[t]) if free > 0 else "no fit" for t in tiers]
        print(
            f"{hf_id} | {params / 1e9:.1f} | {b16 / CTX / 1024:.1f} | {b16 / 2**20:.0f} | {max_req} | {how} | {tps} | {prefill_s(m, gpu, 4096):.2f} | "
            + " | ".join(users),
            flush=True,
        )


if __name__ == "__main__":
    main()

"""Paper model vs measurement (note 12). CPU only; reads level files of the validate-u runs (notes 10-11).

    uv run --with pandas --with pyarrow python scripts/analysis/predict_vs_measured.py <section> \
        --l4 <8a run dir> --l4-vllm <8b> --l40s <9a> --l40s-vllm <9b> --l40s-default <9c> [--out results/analysis/predict]
    section: calibration | replay | users | scale | all     (a run dir holds validate/levels/U=*.parquet)

Calibration = two empty-server numbers measured on the L4 (SGLang FP8 chunk 256, run 8a); everything printed for the
L40S is then a prediction with NOTHING refitted. Heavy level files are not in git: point the options at local copies.
Pure code lives in src/predict/domain (calibration.py, engine_sim.py); this script only reads data and prints tables.
"""

# ruff: noqa: E501  (report-printing script: wide table lines)
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).parent))
import levels as lv  # noqa: E402

from predict.adapters import load_gpu, load_model_spec  # noqa: E402
from predict.domain.calibration import (  # noqa: E402
    decode_overhead_from_tpot,
    prefill_eff_from_slope,
    slope_through_origin,
)
from predict.domain.capacity import decode_step_s, kv_capacity_tokens, predict_users, prefill_s  # noqa: E402
from predict.domain.engine_sim import SimRequest, attainment, simulate  # noqa: E402
from predict.domain.model_spec import ModelSpec  # noqa: E402
from shared.config import load_slos  # noqa: E402

THINK_S = 351.5  # mean think time of the assistant-mix spec (truncated lognormal), note 06
CYCLE_S = THINK_S + 3.0  # a user's mean time between two requests (think + ~3 s wait)
PASS = 0.90
BF16_TPOT_S = (
    0.0339  # batch-1 TPOT of bf16 on the L4 (notes 04 / 06): second, independent check of the overhead
)
SLOS = {s.name: s for s in load_slos()[0]}


def load_run(run: Path) -> dict[int, pd.DataFrame]:
    out = {}
    for f in sorted((run / "validate" / "levels").glob("U=*.parquet")):
        u = lv.level_users(f.name)
        if u is None:
            continue
        d = pd.read_parquet(f)
        d = d[d.status == "ok"].copy().reset_index(drop=True)
        d["t_first"] = d.token_times.map(lambda t: t[0])
        d["t_end"] = d.token_times.map(lambda t: t[-1])
        d["ttft"] = d.t_first - d.t_send
        d["tpot"] = d.token_times.map(lv.tpot)
        d["inflight"] = lv.in_flight_at_send(d.t_send.to_numpy(), d.t_end.to_numpy())
        out[u] = d.sort_values("t_send").reset_index(drop=True)
    return out


def measured_attainment(d: pd.DataFrame, tier: str) -> float:
    lim = d.klass.map(lambda c: lv.ttft_limit(c, tier)).to_numpy()
    return float(((d.ttft.to_numpy() <= lim) & ~(d.tpot.to_numpy() > lv.tpot_limit(tier))).mean())


def empty_server_numbers(levels: dict[int, pd.DataFrame]) -> dict:
    """Requests that arrived on an idle server: TTFT-per-token slope, TPOT p50, and their typical context."""
    e = pd.concat([d[d.inflight == 0] for d in levels.values()])
    e1 = e[e.out_tok > 1]
    return {
        "n": len(e),
        "ttft_s_per_tok": slope_through_origin(e.in_tok.tolist(), e.ttft.tolist()),
        "tpot_s": float(e1.tpot.median()),
        "ctx": int((e1.in_tok + e1.out_tok / 2).median()),
    }


def pool_of(*level_sets: dict[int, pd.DataFrame]) -> list[tuple[str, int, int]]:
    """The workload as (class, prompt tokens, answer tokens) triples: same for every GPU."""
    return [
        (k, int(i), int(o))
        for ls in level_sets
        for d in ls.values()
        for k, i, o in zip(d.klass, d.in_tok, d.out_tok, strict=True)
    ]


def synthetic(pool: list, users: int, horizon_s: float, seed: int) -> list[SimRequest]:
    """Poisson arrivals of the whole population (rate users / cycle), lengths drawn from the pool."""
    rng = random.Random(seed)
    rate, t, out = users / CYCLE_S, 0.0, []
    while True:
        t += rng.expovariate(rate)
        if t > horizon_s:
            return out
        k, i, o = rng.choice(pool)
        out.append(SimRequest(t, i, o, k))


def sim_attainment(
    model, gpu, pool, users, tiers=("strict", "standard", "relaxed"), seeds=(1, 2), horizon_s=1800, warm_s=300
) -> dict:
    acc = {t: [] for t in tiers}
    for s in seeds:
        reqs = synthetic(pool, users, horizon_s, s)
        res = simulate(reqs, model, gpu)
        keep = [(q, r) for q, r in zip(reqs, res, strict=True) if q.t_arrive >= warm_s]
        for t in tiers:
            acc[t].append(attainment([q for q, _ in keep], [r for _, r in keep], SLOS[t]))
    return {t: float(np.mean(v)) for t, v in acc.items()}


def capacity_users(model, gpu, pool, tier: str, lo=50, cap=40_000, **kw) -> tuple[float, str]:
    """Largest U with attainment >= 0.90 (doubling, then bisection; common random numbers). (U, '<'|'>'|'')."""
    if sim_attainment(model, gpu, pool, lo, (tier,), **kw)[tier] < PASS:
        return lo, "<"
    hi = lo * 2
    while sim_attainment(model, gpu, pool, hi, (tier,), **kw)[tier] >= PASS:
        lo, hi = hi, hi * 2
        if hi > cap:
            return lo, ">"
    for _ in range(7):
        mid = (lo + hi) / 2
        if sim_attainment(model, gpu, pool, mid, (tier,), **kw)[tier] >= PASS:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2, ""


def fmt_u(v: tuple[float, str]) -> str:
    return f"{v[1]}{v[0]:.0f}"


def models(kv: str = "fp8"):
    fp8 = load_model_spec("qwen3-4b-fp8", kv_dtype=kv)
    bf16 = load_model_spec("qwen3-4b", kv_dtype="bf16")
    return bf16, fp8


def calibrate(l4: dict[int, pd.DataFrame]):
    _, fp8 = models()
    gpu = load_gpu("L4")
    emp = empty_server_numbers(l4)
    eff = prefill_eff_from_slope(fp8, gpu, emp["ttft_s_per_tok"])
    ovh = decode_overhead_from_tpot(fp8, gpu, emp["tpot_s"], emp["ctx"])
    return emp, eff, ovh


def section_calibration(args, out):
    l4 = load_run(args.l4)
    emp, eff, ovh = calibrate(l4)
    bf16, fp8 = models()
    p = out.write
    p(
        "== A. Calibration: two numbers measured on an EMPTY L4 server (SGLang FP8 + FP8 KV, chunk 256, run 8a)\n"
    )
    p(f"  requests that arrived on an idle server: {emp['n']}\n")
    p(
        f"  prefill  : TTFT = {emp['ttft_s_per_tok'] * 1e3:.3f} ms per prompt token  (datasheet roofline {prefill_s(fp8, load_gpu('L4'), 10000) / 10:.3f} ms/token) -> efficiency {eff:.3f}\n"
    )
    p(
        f"  decode   : TPOT p50 = {emp['tpot_s'] * 1e3:.1f} ms at context ~{emp['ctx']}  (roofline {decode_step_s(fp8, load_gpu('L4'), 1, emp['ctx']) * 1e3:.1f} ms) -> fixed overhead {ovh * 1e3:.1f} ms per step\n"
    )
    gpu4 = load_gpu("L4").calibrated(eff, ovh)
    bf = decode_step_s(bf16, gpu4, 1, 1125) * 1e3
    p(
        f"  check on the same L4, other dtype (bf16, batch 1, ctx 1125): predicted {bf:.1f} ms, measured {BF16_TPOT_S * 1e3:.1f} ms ({100 * (bf / (BF16_TPOT_S * 1e3) - 1):+.0f} %)\n\n"
    )
    p(
        f"== B. Out of sample: the SAME two numbers (eff {eff:.3f}, overhead {ovh * 1e3:.1f} ms) applied to the L40S, nothing refitted\n"
    )
    gpu40 = load_gpu("L40S").calibrated(eff, ovh)
    pred_pf = prefill_s(fp8, gpu40, 10000) / 10000 * 1e3
    pred_tp = decode_step_s(fp8, gpu40, 1, emp["ctx"]) * 1e3
    p(f"  {'run':26}{'prefill ms/tok  meas / pred / err':>38}{'idle TPOT ms  meas / pred / err':>38}\n")
    for name, run in [
        ("9a SGLang chunk 256", args.l40s),
        ("9b vLLM triton 256", args.l40s_vllm),
        ("9c SGLang default chunk", args.l40s_default),
    ]:
        if run is None:
            continue
        e = empty_server_numbers(load_run(run))
        m_pf, m_tp = e["ttft_s_per_tok"] * 1e3, e["tpot_s"] * 1e3
        p(
            f"  {name:26}{m_pf:>14.4f} /{pred_pf:>7.4f} /{100 * (pred_pf / m_pf - 1):>+5.0f} %{m_tp:>16.1f} /{pred_tp:>6.1f} /{100 * (pred_tp / m_tp - 1):>+5.0f} %\n"
        )
    raw_pf = prefill_s(fp8, load_gpu("L40S"), 10000) / 10
    raw_tp = decode_step_s(fp8, load_gpu("L40S"), 1, emp["ctx"]) * 1e3
    p(f"  (paper model without calibration: prefill {raw_pf:.4f} ms/tok, idle TPOT {raw_tp:.1f} ms)\n\n")


def section_replay(args, out):
    l4 = load_run(args.l4)
    _, eff, ovh = calibrate(l4)
    _, fp8 = models()
    p = out.write
    p(
        "== C. Replay: the measured arrivals and lengths of each level through the calibrated simulator (no fitting to these levels)\n"
    )
    p("  attainment sim/meas per tier; TTFT p90 and TPOT p50\n")
    p(
        f"  {'run':14}{'U':>6}{'strict':>13}{'standard':>13}{'relaxed':>13}{'TTFT p90 s':>16}{'TPOT p50 ms':>16}\n"
    )
    for tag, run, gname in [
        ("L4 SGLang", args.l4, "L4"),
        ("L4 vLLM", args.l4_vllm, "L4"),
        ("L40S SGLang", args.l40s, "L40S"),
        ("L40S vLLM", args.l40s_vllm, "L40S"),
    ]:
        if run is None:
            continue
        gpu = load_gpu(gname).calibrated(eff, ovh)
        for u, d in load_run(run).items():
            t0 = d.t_send.min()
            reqs = [
                SimRequest(float(t - t0), int(i), int(o), k)
                for t, i, o, k in zip(d.t_send, d.in_tok, d.out_tok, d.klass, strict=True)
            ]
            res = simulate(reqs, fp8, gpu)
            s = {t: attainment(reqs, res, SLOS[t]) for t in SLOS}
            tt = np.percentile([r.ttft_s for r in res], 90)
            tp = np.nanmedian([r.tpot_s for r in res]) * 1e3
            cells = "".join(
                f"{s[t]:>7.3f}/{measured_attainment(d, t):.3f}" for t in ("strict", "standard", "relaxed")
            )
            p(
                f"  {tag:14}{u:>6}{cells}{tt:>8.2f}/{np.percentile(d.ttft, 90):<6.2f}{tp:>9.1f}/{np.nanmedian(d.tpot) * 1e3:<6.1f}\n"
            )
    p("\n")


def paper_users(model, gpu, tier, in_tok, out_tok) -> float:
    return predict_users(model, gpu, SLOS[tier], in_tok, out_tok, THINK_S, 0.9).users


def section_users(args, out):
    l4 = load_run(args.l4)
    _, eff, ovh = calibrate(l4)
    bf16, fp8 = models()
    pool = pool_of(l4, load_run(args.l4_vllm)) if args.l4_vllm else pool_of(l4)
    in_tok = round(np.mean([i for _, i, _ in pool]))
    out_tok = round(np.mean([o for _, _, o in pool]))
    p = out.write
    p(
        f"== D. Users per tier. Workload = assistant-mix as sent in the runs: mean prompt {in_tok}, mean answer {out_tok} tokens, Z = {THINK_S:g} s\n"
    )
    p(
        "  P0 paper model as in `make predict` (datasheet)   P1 + prefill efficiency + decode overhead, still Little's law\n"
    )
    p(
        "  P2 calibrated engine simulator (head-of-line + chunk interleave, Poisson arrivals, 2 seeds x 1500 s)   MEAS measured (note 10)\n"
    )
    tiers = ("strict", "standard", "relaxed")
    rows = []
    for label, model, gname in [("L4 FP8 (SGLang/vLLM)", fp8, "L4"), ("L40S FP8 (SGLang/vLLM)", fp8, "L40S")]:
        g0 = load_gpu(gname)
        g1 = g0.calibrated(eff, ovh)
        sat = CYCLE_S / (
            in_tok * prefill_s(model, g1, 10_000) / 10_000
        )  # users at which prefill alone fills the GPU
        rows.append((label, "P0 paper", [paper_users(model, g0, t, in_tok, out_tok) for t in tiers]))
        rows.append(
            (label, "P1 calibrated Little", [paper_users(model, g1, t, in_tok, out_tok) for t in tiers])
        )
        rows.append((label, "P1b prefill rho=1", [sat, sat, sat]))
        rows.append((label, "P2 simulator", [capacity_users(model, g1, pool, t) for t in tiers]))
    for label, model, gname in [("L4 bf16", bf16, "L4"), ("L40S bf16", bf16, "L40S")]:
        g0 = load_gpu(gname)
        rows.append((label, "P0 paper", [paper_users(model, g0, t, in_tok, out_tok) for t in tiers]))
    p(f"\n  {'config':24}{'model':24}{'strict':>10}{'standard':>10}{'relaxed':>10}\n")
    for label, name, vals in rows:
        cells = "".join(f"{(fmt_u(v) if isinstance(v, tuple) else f'{v:.0f}'):>10}" for v in vals)
        p(f"  {label:24}{name:24}{cells}\n")
    p(
        "  MEAS L4 FP8 SGLang        (note 10)                <150       ~260       ~560\n  MEAS L4 FP8 vLLM          (note 10)                <150       ~320       ~615\n  MEAS L40S FP8 SGL/vLLM    (note 10)               >1350      >1350      >1350   (standard 0.98 at U 1350, strict 0.89)\n"
    )
    p("  '<' = already below 0.90 at the lowest U tried (50), '>' = still above 0.90 at the limit tried\n\n")
    # ablation: each term alone and together, in the simulator, standard tier
    p("== E. Which missing term costs how much (simulator, standard tier, users with attainment >= 0.90)\n")
    p(f"  {'prefill eff':>12}{'decode overhead':>17}{'L4 users':>12}{'L40S users':>13}\n")
    for e_, o_ in [(1.0, 0.0), (eff, 0.0), (1.0, ovh), (eff, ovh), (eff / 0.85, ovh)]:
        cells = []
        for gname in ("L4", "L40S"):
            cells.append(
                fmt_u(capacity_users(fp8, load_gpu(gname).calibrated(e_, o_), pool, "standard", cap=60_000))
            )
        p(f"  {e_:>12.2f}{o_ * 1e3:>14.1f} ms{cells[0]:>12}{cells[1]:>13}\n")
    p(
        "  last row: as the row above but 15 % fewer prompt tokens to prefill (prefix-cache hit rate of note 07: not modelled elsewhere)\n\n"
    )
    # curve at the measured levels (Poisson instead of the measured arrivals)
    p("== F. Predicted attainment (standard) at the measured levels, synthetic Poisson arrivals\n")
    p(f"  {'GPU':6}{'U':>6}{'sim std':>10}{'meas std (SGLang)':>20}\n")
    for gname, run in [("L4", args.l4), ("L40S", args.l40s)]:
        meas = load_run(run)
        for u in meas:
            s = sim_attainment(fp8, load_gpu(gname).calibrated(eff, ovh), pool, u, ("standard",))["standard"]
            p(f"  {gname:6}{u:>6}{s:>10.3f}{measured_attainment(meas[u], 'standard'):>20.3f}\n")
    p("\n")


# Qwen3 dense architectures (official model cards / HF config.json; NOT cached in this repo: assumption, flagged in note 12)
DENSE = {
    "qwen3-4b": dict(params=4_022_468_096, layers=36, kv_heads=8, head_dim=128, hidden=2560),
    "qwen3-8b": dict(params=8_190_735_360, layers=36, kv_heads=8, head_dim=128, hidden=4096),
    "qwen3-14b": dict(params=14_768_307_200, layers=40, kv_heads=8, head_dim=128, hidden=5120),
    "qwen3-32b": dict(params=32_762_123_264, layers=64, kv_heads=8, head_dim=128, hidden=5120),
}


def section_scale(args, out):
    l4 = load_run(args.l4)
    _, eff, ovh = calibrate(l4)
    pool = pool_of(l4)
    specs = {k: ModelSpec(weight_bytes=1, kv_bytes=1, **v) for k, v in DENSE.items()}
    specs["qwen3-30b-a3b (MoE)"] = load_model_spec("qwen3-30b-a3b-fp8", kv_dtype="fp8")
    p = out.write
    p(
        "== G. Model-size scaling, FP8 weights + FP8 KV, chunk 256 -- PREDICTION, NOT MEASURED (4B on L4 / L40S is the measured anchor)\n"
    )
    p(
        f"  calibration from the L4 4B run: prefill eff {eff:.3f}, decode overhead {ovh * 1e3:.1f} ms; MoE efficiency unknown (assumed equal)\n"
    )
    p(
        f"  {'model':22}{'GPU':6}{'weights GB':>11}{'fits':>6}{'KV tok':>9}{'idle TPOT ms':>13}{'prefill ms/tok':>15}{'TTFT 4k s':>10}{'std users (sim)':>17}\n"
    )
    for name, m in specs.items():
        for gname in ("L4", "L40S"):
            g = load_gpu(gname).calibrated(eff, ovh)
            kv = kv_capacity_tokens(m, g, 0.9)
            fits = kv >= 20_000
            tpot = decode_step_s(m, g, 1, 1000) * 1e3
            pf = prefill_s(m, g, 256) / 256 * 1e3
            t4k = prefill_s(m, g, 4096)  # the prompt alone on an idle engine
            if not fits:
                std = "n/a (no fit)"
            elif tpot > SLOS["standard"].tpot_s * 1e3:
                std = "0 (idle TPOT>50)"
            else:
                std = fmt_u(capacity_users(m, g, pool, "standard", cap=60_000, horizon_s=1200, warm_s=200))
            p(
                f"  {name:22}{gname:6}{m.weight_bytes_total / 1e9:>11.1f}{'yes' if fits else 'NO':>6}{kv:>9}{tpot:>13.1f}{pf:>15.3f}{t4k:>10.2f}{std:>17}\n"
            )
    p(
        "  fits = weights + at least 20k tokens of FP8 KV inside 90 % of GPU memory. TTFT 4k = a 4096-token prompt alone (chunked prefill speed).\n\n"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("section", choices=["calibration", "replay", "users", "scale", "all"])
    for k in ("l4", "l4-vllm", "l40s", "l40s-vllm", "l40s-default"):
        ap.add_argument(f"--{k}", type=Path)
    ap.add_argument("--out", type=Path, help="directory: one <section>.txt per section (default: stdout)")
    a = ap.parse_args()
    secs = {
        "calibration": section_calibration,
        "replay": section_replay,
        "users": section_users,
        "scale": section_scale,
    }
    for name in secs if a.section == "all" else [a.section]:
        if a.out:
            a.out.mkdir(parents=True, exist_ok=True)
            with open(a.out / f"{name}.txt", "w") as f:
                secs[name](a, f)
        else:
            secs[name](a, sys.stdout)


if __name__ == "__main__":
    main()

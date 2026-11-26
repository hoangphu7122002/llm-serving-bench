"""Cost fit, ceiling arithmetic, roofline and cost per user from stored runs (plan 0.4, 0.7, 0.8, 0.12).

    python scripts/analysis/cost_fit.py [--runs results] [--out results/analysis/report/cost-fit.txt]
                                        [--light-users 4] [--tpot-users 16] [--boot 2000] [--edge 225]

CPU only. Needs polars (default `data` group) to read the per-request files <group>/levels/[rep<k>_]U=<U>.parquet that are
committed in git (columns t_send, token_times, in_tok, out_tok, status). Sections of the output:

1. TTFT = a + b x prompt tokens, from requests of light levels (U <= --light-users), per group (engine + config).
   TPOT = c + d x concurrent decoding sequences, from levels with U <= --tpot-users. 95 % intervals = percentile bootstrap
   over requests (seed 0). Requests of one user are correlated, so the intervals are a little too narrow.
2. Ceiling arithmetic: requests/s = prefill tokens/s / mean prompt tokens; users = requests/s x (think + turn time).
3. Roofline on paper: FLOP and bytes per token of Qwen3-4B against the L4 datasheet peaks (configs/hardware.yaml).
4. Cost per user: users per USD-hour from the standard edges and the price per GPU-hour.

Per-request files of runs that were not committed (everything on the Hub) are NOT read: the fit covers what git holds.
Pure helpers (no I/O): ols, bootstrap_ols, ttft_ms, tpot_ms, mean_concurrency, ceiling, roofline, cost_rows.
Tests: tests/unit/scripts/test_cost_fit.py.
"""

# ruff: noqa: E501  (report-printing script: wide table lines)
from __future__ import annotations

import argparse
import random
import re
import statistics
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
LEVEL_RE = re.compile(r"(?:rep(\d+)_)?U=(\d+)\.parquet")

# Workload as it was sent, quoted from note 12 (docs/notes/12-paper-model-vs-measured.md, header and section 3).
MEAN_IN_TOK = 2004
MEAN_OUT_TOK = 96
THINK_S = 351.5
# Calibration quoted from note 12 section 2/3: L4 FP8, SGLang chunk 256, requests that met an empty L4 (run 8a, 167 requests).
NOTE12_PREFILL_MS_PER_TOK = 0.197
NOTE12_IDLE_TPOT_MS = 21.6
# Paper-model users quoted from note 12 section 3 (L4 FP8, standard): datasheet, calibrated Little, prefill-only, simulator.
NOTE12_USERS = (("paper, datasheet + Little", 5301), ("paper + prefill 17 % + 7.8 ms/step", 3918),
                ("prefill alone fills the GPU (rho = 1)", 897), ("simulator, head-of-line + chunks", 159))

# Qwen3-4B-Instruct-2507 architecture: HF config.json (cached at ~/.cache/llm-serving-bench/hf/Qwen__Qwen3-4B-Instruct-2507,
# not in git); params 4 022 468 096 is configs/models.yaml.
ARCH = {"layers": 36, "hidden": 2560, "heads": 32, "kv_heads": 8, "head_dim": 128, "inter": 9728, "vocab": 151936,
        "params": 4_022_468_096}

# Standard-tier edges (users) and price. Edges: docs/results/final-capacity-summary.md (L4) and results-slo-table.md runs
# 9a/10a (L40S SGLang, 1434 holds 0.914, 1518 fails 0.849), 9b/10b (L40S vLLM, 1602 holds 0.934, 1687 fails 0.883).
# Price per GPU-hour, GPU only: CHANGELOG Step 164 (L4 0.80), docs/plan/roadmap-features.md and Step 165 (L40S 1.95).
EDGES = (
    ("1 x L4 (SGLang FP8)", 1, "L4", 225, "24a, 3 seeds, borderline (mean - sd 0.889)"),
    ("2 x L4 length-aware", 2, "L4", 640, "15f, 3 seeds, holds; 800 fails"),
    ("4 x L4 2 long + 2 short", 4, "L4", 1200, "18m, 3 seeds, holds; 1500 fails (1 seed)"),
    ("1 x L40S (SGLang FP8)", 1, "L40S", 1434, "10a, 1 seed, holds 0.914; 1518 fails"),
    ("1 x L40S (vLLM FP8)", 1, "L40S", 1602, "10b, 1 seed, holds 0.934; 1687 fails"),
)
PRICE_PER_GPU_H = {"L4": 0.80, "L40S": 1.95}


# ---------------------------------------------------------------- pure helpers
def ols(xs: list[float], ys: list[float]) -> tuple[float, float]:
    """Least squares y = a + b x. Raises ValueError when x has no spread (b not identifiable)."""
    n = len(xs)
    if n < 3 or n != len(ys):
        raise ValueError("need >= 3 points")
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 1e-12:
        raise ValueError("x has no spread")
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / sxx
    return my - b * mx, b


def _pct(sorted_vals: list[float], q: float) -> float:
    return sorted_vals[min(len(sorted_vals) - 1, max(0, round(q * (len(sorted_vals) - 1))))]


def bootstrap_ols(xs: list[float], ys: list[float], reps: int = 2000, seed: int = 0):
    """95 % percentile bootstrap of (a, b) over resampled points: ((a_lo, a_hi), (b_lo, b_hi))."""
    rng = random.Random(seed)
    n = len(xs)
    aa: list[float] = []
    bb: list[float] = []
    for _ in range(reps):
        idx = [rng.randrange(n) for _ in range(n)]
        try:
            a, b = ols([xs[i] for i in idx], [ys[i] for i in idx])
        except ValueError:
            continue
        aa.append(a)
        bb.append(b)
    if len(aa) < reps // 2:
        raise ValueError("bootstrap degenerate")
    aa.sort()
    bb.sort()
    return (_pct(aa, 0.025), _pct(aa, 0.975)), (_pct(bb, 0.025), _pct(bb, 0.975))


def ttft_ms(t_send: float, token_times: list[float]) -> float:
    return (token_times[0] - t_send) * 1000.0


def tpot_ms(token_times: list[float]) -> float:
    """Mean gap between streamed tokens after the first one (ms)."""
    return (token_times[-1] - token_times[0]) / (len(token_times) - 1) * 1000.0


def mean_concurrency(spans: list[tuple[float, float]]) -> list[float]:
    """For each span (first token, last token) the time-weighted mean number of spans alive inside it (itself included)."""
    out = []
    for s, e in spans:
        if e <= s:
            out.append(1.0)
            continue
        overlap = sum(max(0.0, min(e, e2) - max(s, s2)) for s2, e2 in spans)
        out.append(overlap / (e - s))
    return out


def ceiling(prefill_ms_per_tok: float, turn_s: float, mean_in: float = MEAN_IN_TOK, think_s: float = THINK_S,
            edge: float | None = None) -> dict:
    """Prefill-only ceiling: req/s = (1000 / ms_per_tok) / mean_in; users = req/s x (think + turn)."""
    tok_s = 1000.0 / prefill_ms_per_tok
    req_s = tok_s / mean_in
    users = req_s * (think_s + turn_s)
    row = {"prefill_tok_s": tok_s, "req_s": req_s, "users": users}
    if edge:
        row["busy_at_edge"] = edge / (think_s + turn_s) * mean_in * prefill_ms_per_tok / 1000.0
        row["ceiling_over_edge"] = users / edge
    return row


def roofline(hw: dict, arch: dict = ARCH, mean_in: int = MEAN_IN_TOK, chunk: int = 256) -> dict:
    """FLOP per token and bytes per decode step of the dense Qwen3-4B against datasheet peaks hw (configs/hardware.yaml row)."""
    h, kvh, hd, nh, ly = arch["hidden"], arch["kv_heads"], arch["head_dim"], arch["heads"], arch["layers"]
    attn_params = h * nh * hd + 2 * h * kvh * hd + nh * hd * h
    mlp_params = 3 * h * arch["inter"]
    body = ly * (attn_params + mlp_params)
    embed = arch["vocab"] * h  # tied with lm_head
    flop_2p = 2.0 * arch["params"]
    flop_body = 2.0 * body
    flop_attn = 4.0 * nh * hd * ly * (mean_in / 2.0)  # QK and AV at the mean position of a prompt of mean_in tokens
    kv_b_fp8 = 2 * ly * kvh * hd * 1
    bw = hw["bw_gb_s"] * 1e9
    ctx = mean_in + MEAN_OUT_TOK / 2
    out = {
        "body_params": body, "embed_params": embed, "flop_2p": flop_2p, "flop_body": flop_body, "flop_attn": flop_attn,
        "kv_bytes_tok_fp8": kv_b_fp8, "kv_bytes_tok_bf16": 2 * kv_b_fp8, "ctx": ctx,
        "ridge_fp8": hw["tflops_fp8"] * 1e12 / bw, "ridge_bf16": hw["tflops_bf16"] * 1e12 / bw,
    }
    for name, wbytes, kvb, peak in (("fp8", 1, kv_b_fp8, hw["tflops_fp8"]), ("bf16", 2, 2 * kv_b_fp8, hw["tflops_bf16"])):
        weights = arch["params"] * wbytes
        step_bytes = weights + kvb * ctx
        out[f"{name}_decode_step_bytes"] = step_bytes
        out[f"{name}_decode_floor_ms"] = step_bytes / bw * 1000
        out[f"{name}_prefill_compute_ms_tok"] = flop_2p / (peak * 1e12) * 1000
        out[f"{name}_chunk_compute_ms"] = chunk * flop_2p / (peak * 1e12) * 1000
        out[f"{name}_chunk_weight_read_ms"] = weights / bw * 1000
        out[f"{name}_chunk_floor_ms_tok"] = max(out[f"{name}_chunk_compute_ms"], out[f"{name}_chunk_weight_read_ms"]) / chunk
    return out


def cost_rows(edges=EDGES, prices=PRICE_PER_GPU_H) -> list[dict]:
    rows = []
    for label, n, gpu, users, src in edges:
        per_h = n * prices[gpu]
        rows.append({"layout": label, "gpus": n, "gpu": gpu, "users": users, "usd_h": per_h,
                     "users_per_usd_h": users / per_h, "usd_h_per_1k": per_h / users * 1000, "source": src})
    return rows


# ---------------------------------------------------------------- I/O
def group_label(group: Path) -> str:
    cfg = yaml.safe_load((group / "config.resolved.yaml").read_text()) if (group / "config.resolved.yaml").exists() else {}
    args = cfg.get("engine_args") or {}
    extra = ", ".join(f"{k} {v}" for k, v in args.items())
    return f"{cfg.get('engine', '?')}; {cfg.get('model', '?')}" + (f"; {extra}" if extra else "")


def load_level(path: Path) -> list[dict]:
    """Rows of one per-request parquet: ok requests with >= 2 streamed tokens."""
    import polars as pl

    d = pl.read_parquet(path)
    rows = []
    for t_send, tt, in_tok, status, out_tok in zip(d["t_send"], d["token_times"], d["in_tok"], d["status"], d["out_tok"], strict=True):
        if status == "ok" and tt is not None and len(tt) >= 2:
            rows.append({"t_send": t_send, "tt": tt, "in_tok": in_tok, "out_tok": out_tok})
    return rows


def find_levels(root: Path) -> dict[Path, list[tuple[int, int, Path]]]:
    """group dir -> [(U, rep, parquet)] for every levels/ folder under root."""
    groups: dict[Path, list[tuple[int, int, Path]]] = {}
    for p in sorted(root.rglob("levels/*U=*.parquet")):
        m = LEVEL_RE.fullmatch(p.name)
        if m and not p.name.startswith("gpu_"):
            groups.setdefault(p.parent.parent, []).append((int(m.group(2)), int(m.group(1) or 0), p))
    return groups


def fit_group(levels: list[tuple[int, int, Path]], light: int, tpot_users: int, reps: int) -> dict:
    res: dict = {"ttft": None, "tpot": None, "ttft_note": "", "n_ttft": 0, "n_tpot": 0}
    xs, ys = [], []
    for u, _rep, p in levels:
        if u <= light:
            for r in load_level(p):
                xs.append(float(r["in_tok"]))
                ys.append(ttft_ms(r["t_send"], r["tt"]))
    res["n_ttft"] = len(xs)
    res["us_ttft"] = sorted({u for u, _r, _p in levels if u <= light})
    if xs:
        res["ttft_mean_ms"] = statistics.mean(ys)
        res["in_tok_mean"] = statistics.mean(xs)
    if len(xs) >= 10:
        try:
            a, b = ols(xs, ys)
            (alo, ahi), (blo, bhi) = bootstrap_ols(xs, ys, reps)
            res["ttft"] = (a, alo, ahi, b, blo, bhi)
        except ValueError:
            res["ttft_note"] = "prompt length constant: slope not identifiable"
    cx, cy = [], []
    for u, _rep, p in levels:
        if u <= tpot_users:
            rows = load_level(p)
            conc = mean_concurrency([(r["tt"][0], r["tt"][-1]) for r in rows])
            for r, c in zip(rows, conc, strict=True):
                if len(r["tt"]) >= 8:
                    cx.append(c)
                    cy.append(tpot_ms(r["tt"]))
    res["n_tpot"] = len(cx)
    if len(cx) >= 10:
        try:
            c0, d0 = ols(cx, cy)
            (clo, chi), (dlo, dhi) = bootstrap_ols(cx, cy, reps)
            res["tpot"] = (c0, clo, chi, d0, dlo, dhi)
        except ValueError:
            pass
    return res


# ---------------------------------------------------------------- report
def render(root: Path, light: int, tpot_users: int, reps: int, edge: float) -> str:
    out: list[str] = []
    w = out.append
    hw = yaml.safe_load((ROOT / "configs" / "hardware.yaml").read_text())["L4"]
    w(f"# cost_fit.py output. Rebuild: python scripts/analysis/cost_fit.py --runs {root.relative_to(ROOT) if root.is_relative_to(ROOT) else root}")
    w(f"# light = U <= {light} (TTFT), U <= {tpot_users} (TPOT); bootstrap {reps} reps, seed 0, 95 % percentile intervals\n")

    w("## 1. TTFT = a + b x prompt tokens, TPOT = c + d x concurrent decoding sequences")
    w("group | levels (U) | n | mean in tok | a ms [95 %] | b ms/token [95 %] | 1/b tok/s | TPOT c ms [95 %] | d ms/seq [95 %] | n tpot")
    fits = {}
    for group, levels in find_levels(root).items():
        f = fit_group(levels, light, tpot_users, reps)
        if f["n_ttft"] < 10 and not f["tpot"]:
            continue
        fits[group] = f
        name = f"{group.parent.name}/{group.name}" if group.parent.name != "results" else group.name
        label = group_label(group)
        tt = f["ttft"]
        if tt:
            ttxt = f"{tt[0]:.0f} [{tt[1]:.0f}, {tt[2]:.0f}] | {tt[3]:.3f} [{tt[4]:.3f}, {tt[5]:.3f}] | {1000 / tt[3]:,.0f}"
        elif f["n_ttft"]:
            ttxt = f"mean TTFT {f['ttft_mean_ms']:.0f} (constant prompt, {f['in_tok_mean']:.0f} tok: a, b not separable) | - | -"
        else:
            ttxt = "no light level in git | - | -"
        pt = f["tpot"]
        ptxt = f"{pt[0]:.1f} [{pt[1]:.1f}, {pt[2]:.1f}] | {pt[3]:.2f} [{pt[4]:.2f}, {pt[5]:.2f}]" if pt else "- | -"
        mean_in = f"{f['in_tok_mean']:.0f}" if f["n_ttft"] else "-"
        w(f"{name} ({label}) | {','.join(map(str, f['us_ttft'])) or '-'} | {f['n_ttft']} | {mean_in} | {ttxt} | {ptxt} | {f['n_tpot']}")
    w("\nMissing: no per-request file of a vLLM run, an FP8 run or a run past U 16 is committed (they live on the Hub), so no vLLM and no FP8 fit.")

    w("\n## 2. Ceiling arithmetic: users = (prefill tok/s / mean prompt tok) x (think + turn time)")
    w(f"workload as sent (note 12): mean prompt {MEAN_IN_TOK} tok, mean answer {MEAN_OUT_TOK} tok, think {THINK_S} s; turn = a + b x prompt + (answer - 1) x TPOT")
    w("prefill speed source | ms/token | tok/s | turn s | req/s cap | users cap | prefill busy at edge | cap / edge")
    scen = []
    for group, f in fits.items():
        if f["ttft"] and f["tpot"]:
            a, b = f["ttft"][0], f["ttft"][3]
            c = f["tpot"][0] + f["tpot"][3]  # TPOT at one sequence
            scen.append((f"fit {group.parent.name[-22:]}/{group.name}", b, (a + b * MEAN_IN_TOK) / 1000 + (MEAN_OUT_TOK - 1) * c / 1000))
    scen.append(("note 12 FP8 chunk 256, run 8a", NOTE12_PREFILL_MS_PER_TOK,
                 NOTE12_PREFILL_MS_PER_TOK * MEAN_IN_TOK / 1000 + (MEAN_OUT_TOK - 1) * NOTE12_IDLE_TPOT_MS / 1000))
    scen.append(("plan section 0: ~5k tok/s, Step 59", 0.2, 0.2 * MEAN_IN_TOK / 1000 + (MEAN_OUT_TOK - 1) * NOTE12_IDLE_TPOT_MS / 1000))
    for name, b, turn in scen:
        c = ceiling(b, turn, edge=edge)
        w(f"{name} | {b:.3f} | {c['prefill_tok_s']:,.0f} | {turn:.2f} | {c['req_s']:.2f} | {c['users']:,.0f} | {c['busy_at_edge']:.0%} | {c['ceiling_over_edge']:.1f}x")
    w(f"edge = {edge:.0f} users (1 x L4, standard, 3 seeds, Step 98 / run 24a). Paper model, L4 FP8 standard users (note 12 section 3): "
      + "; ".join(f"{n} {u}" for n, u in NOTE12_USERS) + "; measured 260 (SGLang) / 320 (vLLM) for the same row of note 12.")

    r = roofline(hw)
    w("\n## 3. Roofline on paper (Qwen3-4B on L4; peaks are NVIDIA datasheet dense numbers as recorded in configs/hardware.yaml)")
    w(f"L4 datasheet: {hw['tflops_fp8']} TFLOPS FP8, {hw['tflops_bf16']} TFLOPS BF16 (dense; the headline numbers with sparsity are 2x), {hw['bw_gb_s']} GB/s")
    w(f"params {ARCH['params']:,} = body {r['body_params']:,} + embedding/lm_head (tied) {r['embed_params']:,} + norms")
    w(f"FLOP per token: 2 x params {r['flop_2p'] / 1e9:.2f} G | body only {r['flop_body'] / 1e9:.2f} G | attention at mean position of a {MEAN_IN_TOK}-token prompt +{r['flop_attn'] / 1e9:.2f} G")
    w(f"ridge point (peak FLOP / peak bytes): FP8 {r['ridge_fp8']:.0f} FLOP/byte, BF16 {r['ridge_bf16']:.0f} FLOP/byte")
    w("prefill | datasheet compute floor ms/token | tok/s | 256-token chunk: compute ms | weight read ms | floor ms/token")
    for k in ("fp8", "bf16"):
        w(f"{k} | {r[f'{k}_prefill_compute_ms_tok']:.4f} | {1000 / r[f'{k}_prefill_compute_ms_tok']:,.0f} | {r[f'{k}_chunk_compute_ms']:.1f} | {r[f'{k}_chunk_weight_read_ms']:.1f} | {r[f'{k}_chunk_floor_ms_tok']:.4f}")
    w("achieved prefill | ms/token | tok/s | TFLOPS (2 x params) | share of FP8 peak | share of BF16 peak")
    achieved = [("note 12, FP8 chunk 256, run 8a", NOTE12_PREFILL_MS_PER_TOK), ("plan section 0, ~5k tok/s", 0.2)]
    for group, f in fits.items():
        if f["ttft"]:
            achieved.append((f"fit {group.parent.name[-22:]}/{group.name} (bf16, default chunk)", f["ttft"][3]))
    for name, b in achieved:
        tf = r["flop_2p"] / (b / 1000) / 1e12
        w(f"{name} | {b:.3f} | {1000 / b:,.0f} | {tf:.0f} | {tf / hw['tflops_fp8']:.0%} | {tf / hw['tflops_bf16']:.0%}")
    w(f"decode, batch 1, mean context {r['ctx']:.0f} tok | bytes/step | datasheet floor ms | tok/s ceiling")
    for k, kv in (("fp8", r["kv_bytes_tok_fp8"]), ("bf16", r["kv_bytes_tok_bf16"])):
        w(f"{k} weights, KV {kv:,} B/token | {r[f'{k}_decode_step_bytes'] / 1e9:.2f} GB | {r[f'{k}_decode_floor_ms']:.1f} | {1000 / r[f'{k}_decode_floor_ms']:.0f}")
    meas = (("FP8 idle TPOT 21.6 ms (note 12 section 2, run 8a)", "fp8", 21.6), ("bf16 idle TPOT 33.9 ms (note 12 section 2)", "bf16", 33.9))
    for name, k, ms in meas:
        gbs = r[f"{k}_decode_step_bytes"] / (ms / 1000) / 1e9
        w(f"{name} | {gbs:.0f} GB/s achieved = {gbs / hw['bw_gb_s']:.0%} of {hw['bw_gb_s']} GB/s")

    w("\n## 4. Cost per user (standard edge, GPU price only)")
    w("layout | users at edge | USD per hour | users per USD-hour | USD per hour per 1000 users | edge source")
    for c in cost_rows():
        w(f"{c['layout']} | {c['users']} | {c['usd_h']:.2f} | {c['users_per_usd_h']:.0f} | {c['usd_h_per_1k']:.2f} | {c['source']}")
    w(f"price per GPU-hour: L4 {PRICE_PER_GPU_H['L4']:.2f} (Step 164), L40S {PRICE_PER_GPU_H['L40S']:.2f} (roadmap-features.md, Step 165); CPU, RAM and idle time are not included.")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=str(ROOT / "results"), help="folder searched for <group>/levels/U=*.parquet")
    ap.add_argument("--out", default=str(ROOT / "results/analysis/report/cost-fit.txt"))
    ap.add_argument("--light-users", type=int, default=4, help="levels with U <= this count as light load for the TTFT fit")
    ap.add_argument("--tpot-users", type=int, default=16, help="levels with U <= this feed the TPOT vs concurrency fit")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--edge", type=float, default=225, help="measured 1 x L4 standard edge in users (Step 98)")
    a = ap.parse_args()
    text = render(Path(a.runs).resolve(), a.light_users, a.tpot_users, a.boot, a.edge)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()

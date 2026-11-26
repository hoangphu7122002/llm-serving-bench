"""Chapter 4 figures (the paper model and how far it is from the measurements).

    PYTHONPATH=src python3 docs/report/figures/src/ch04_figs.py            (from the repository root)

Inputs : configs/hardware.yaml, configs/models.yaml (+ the cached HF config.json) through src/predict,
         results/analysis/predict/{make-predict,calibration,replay,users,scale}.txt (note 12; the level files that
         produced them are on HF, so these tables are parsed, not recomputed),
         docs/report/figures/data/ch01-attainment.csv (measured attainment per level, results-slo-table.md),
         and the constants below, each with its source.
Outputs: docs/report/figures/fig-ch04-*.png and docs/report/figures/data/ch04-*.csv (see data/SOURCES.txt).
Every number is measured, modelled or assumed; the comment on each constant says which.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))
from predict.adapters import load_gpu, load_model_spec  # noqa: E402
from predict.domain.capacity import decode_step_s, kv_capacity_tokens, prefill_s  # noqa: E402

from style import DATA, REPO, plt, save  # noqa: E402

PRED = REPO / "results" / "analysis" / "predict"
BLUE, ORANGE, GREEN, PINK, GREY, RED = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#666666", "#B2182B"

# ---- constants -----------------------------------------------------------------------------------------------------
IN_TOK, OUT_TOK = 2004, 96  # mean prompt and answer of the assistant mix as sent (note 12, header): measured on the mix
CTX_AVG = IN_TOK + OUT_TOK // 2  # mean context during decode, the way capacity.max_concurrency uses it
POOL_TOKENS = 200_067  # KV pool SGLang logged on one L4 in run 24a, FP8 weights + FP8 KV (note 32 section 4; note 20 quotes 199,770 from another log)
KV_PEAK_TOKENS, KV_PEAK_RUNNING = 22_000, 9  # note 32 section 4, run 24a: token usage max 0.11, running max 9 (measured)
PREFILL_MS_TOK = 0.197  # measured on an idle L4, run 8a (note 12 section 4)
TPOT_IDLE_MS, TPOT_IDLE_CTX = 21.6, 1486  # idem
EFF, OVH_MS = 0.169, 7.8  # the two calibration numbers (results/analysis/predict/calibration.txt)

L4 = load_gpu("L4")
L40S = load_gpu("L40S")
FP8 = load_model_spec("qwen3-4b-fp8", kv_dtype="fp8")
BF16 = load_model_spec("qwen3-4b", kv_dtype="bf16")
L4C = L4.calibrated(EFF, OVH_MS / 1e3)
L40SC = L40S.calibrated(EFF, OVH_MS / 1e3)


def box(ax, x, y, w, h, text, fc="#F2F2F2", ec="#333333", fs=7.4, bold=False, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8", fc=fc, ec=ec, lw=0.9, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, x1, y1, x2, y2, style="-|>", ls="-", color="#333333", rad=0.0, lw=0.9):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=9, lw=lw, color=color, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}"))


# ---- parsers of the note-12 result tables ----------------------------------------------------------------------------
def parse_make_predict() -> pd.DataFrame:
    rows, head = [], None
    for line in (PRED / "make-predict.txt").read_text().splitlines():
        if line.startswith("## "):
            head = line[3:].strip()
        m = re.match(r"^(strict|standard|relaxed)\s+(\d+)\s+(tpot|kv|ttft)\s+(\d+)ms\s+([\d.]+)ms\s+([\d.]+)s\s+(\d+)\s*$", line)
        if m and head:
            rows.append(dict(config=head, tier=m[1], C=int(m[2]), limit=m[3], ttft_ms=int(m[4]), tpot_ms=float(m[5]), R_s=float(m[6]), users=int(m[7])))
    return pd.DataFrame(rows)


def parse_replay() -> pd.DataFrame:
    rows = []
    for line in (PRED / "replay.txt").read_text().splitlines():
        m = re.match(r"^\s+(L4|L40S) (SGLang|vLLM)\s+(\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)", line)
        if not m:
            continue
        for tier, cell in zip(("strict", "standard", "relaxed"), (m[4], m[5], m[6])):
            s, a = (float(v) for v in cell.split("/"))
            rows.append(dict(gpu=m[1], engine=m[2], U=int(m[3]), tier=tier, sim=s, meas=a))
    return pd.DataFrame(rows)


def parse_scale() -> pd.DataFrame:
    rows = []
    pat = re.compile(r"^\s+(qwen3-\S+(?: \(MoE\))?)\s+(L4|L40S)\s+([\d.]+)\s+(yes|NO)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(.*?)\s*$")
    for line in (PRED / "scale.txt").read_text().splitlines():
        m = pat.match(line)
        if m:
            rows.append(dict(model=m[1], gpu=m[2], weights_gb=float(m[3]), fits=m[4] == "yes", kv_tokens=int(m[5]), idle_tpot_ms=float(m[6]),
                             prefill_ms_tok=float(m[7]), ttft_4k_s=float(m[8]), std_users=m[9]))
    return pd.DataFrame(rows)


def parse_ablation() -> pd.DataFrame:
    rows, on = [], False
    for line in (PRED / "users.txt").read_text().splitlines():
        if line.startswith("== E."):
            on = True
            continue
        if on and line.startswith("=="):
            break
        m = re.match(r"^\s+([\d.]+)\s+([\d.]+) ms\s+(\d+)\s+(\d+)\s*$", line)
        if on and m:
            rows.append(dict(prefill_eff=float(m[1]), overhead_ms=float(m[2]), L4=int(m[3]), L40S=int(m[4])))
    return pd.DataFrame(rows)


def parse_users() -> pd.DataFrame:
    rows = []
    for line in (PRED / "users.txt").read_text().splitlines():
        m = re.match(r"^\s{2}(L4 FP8|L40S FP8|L4 bf16|L40S bf16)[^\s]*(?: \(SGLang/vLLM\))?\s+(P0 paper|P1 calibrated Little|P1b prefill rho=1|P2 simulator)\s+(<?\d+)\s+(<?\d+)\s+(<?\d+)\s*$", line)
        if m:
            rows.append(dict(config=m[1], model=m[2], strict=m[3], standard=m[4], relaxed=m[5]))
    return pd.DataFrame(rows)


# ---- 1. roofline of the L4 -----------------------------------------------------------------------------------------------
def fig_roofline():
    bw = L4.bw_bytes_s
    bf, f8 = L4.flops_bf16, L4.flops_fp8
    x = np.logspace(-0.1, 4.3, 500)
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    ax.plot(x, np.minimum(bw * x, bf) / 1e12, color=BLUE, lw=1.8, ls="--", label="bf16 roof (121 TFLOPS)")
    ax.plot(x, np.minimum(bw * x, f8) / 1e12, color=ORANGE, lw=2.0, label="FP8 roof (242 TFLOPS)")
    ax.axvline(bf / bw, color=BLUE, lw=0.7, ls=":")
    ax.axvline(f8 / bw, color=ORANGE, lw=0.7, ls=":")
    ax.text(bf / bw * 0.94, 0.14, f"ridge {bf / bw:.0f}", color=BLUE, fontsize=7.6, rotation=90, ha="right", va="bottom")
    ax.text(f8 / bw * 1.06, 0.14, f"ridge {f8 / bw:.0f}", color=ORANGE, fontsize=7.6, rotation=90, ha="left", va="bottom")

    P = FP8.params
    kv = FP8.kv_bytes_per_token

    def point(batch, ctx):  # decode step: 2P FLOP per request, weights once + every request's KV
        return 2 * P * batch / (P * FP8.weight_bytes + batch * ctx * kv)

    pts = [
        (point(1, TPOT_IDLE_CTX), "decode,\n1 request", (3.2, 0.5), "left"),
        (point(16, CTX_AVG), "decode,\n16 requests", (16, 3.0), "left"),
        (2 * 256 / FP8.weight_bytes, "prefill chunk\nof 256 tokens", (90, 160), "center"),
        (2 * IN_TOK / FP8.weight_bytes, "prefill of a 2,004-token\nprompt in one pass", (4000, 480), "center"),
    ]
    for xi, label, xy, ha in pts:
        yi = min(bw * xi, f8) / 1e12
        ax.plot([xi], [yi], "o", color="#333333", ms=5.5, zorder=5)
        ax.annotate(label, (xi, yi), xytext=xy, fontsize=7.6, ha=ha, va="center", arrowprops=dict(arrowstyle="-", lw=0.6, color=GREY))
    # measured points (red stars): same x, lower y
    meas = [
        (point(1, TPOT_IDLE_CTX), 2 * P / (TPOT_IDLE_MS / 1e3) / 1e12, "measured 21.6 ms per step\n(64 % of the roof)", (0.55, 0.19)),
        (2 * 256 / FP8.weight_bytes, 2 * P / (PREFILL_MS_TOK / 1e3) / 1e12, "measured 0.197 ms per token\n(17 % of the FP8 peak)", (1100, 22)),
    ]
    for xi, yi, label, xy in meas:
        ax.plot([xi], [yi], "*", color=RED, ms=11, mec="#333333", mew=0.5, zorder=6)
        ax.annotate(label, (xi, yi), xytext=xy, fontsize=7.6, ha="left", va="center", color=RED,
                    arrowprops=dict(arrowstyle="-", lw=0.6, color=RED))
        top = min(bw * xi, f8) / 1e12
        ax.annotate("", (xi, yi * 1.12), (xi, top * 0.9), arrowprops=dict(arrowstyle="->", lw=0.8, color=RED, ls="--"))
    ax.text(1.0, 12, "memory-bound: the 300 GB/s\nof memory sets the speed", fontsize=7.8, color=GREY, va="center")
    ax.text(5000, 70, "compute-bound: the\ntensor cores set the speed", fontsize=7.8, color=GREY, va="center", ha="center")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.8, 2.2e4)
    ax.set_ylim(0.12, 700)
    ax.set_xlabel("arithmetic intensity (FLOP per byte read from memory), FP8 weights and FP8 KV cache")
    ax.set_ylabel("attainable speed (TFLOPS)")
    ax.legend(loc="upper left", frameon=False)
    save(fig, "fig-ch04-roofline.png")


# ---- 2. decode step vs batch, prefill time per token vs chunk -------------------------------------------------------------
def fig_decode_prefill():
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.9, 3.2), gridspec_kw={"wspace": 0.32})
    bs = np.arange(1, 129)
    d0 = np.array([decode_step_s(FP8, L4, int(n), CTX_AVG) * 1e3 for n in bs])
    d1 = np.array([decode_step_s(FP8, L4C, int(n), CTX_AVG) * 1e3 for n in bs])
    a.plot(bs, d0, color=ORANGE, lw=1.9, label="datasheet roofline")
    a.plot(bs, d1, color=BLUE, lw=1.9, ls="--", label="calibrated (+7.8 ms)")
    kv_c = kv_capacity_tokens(FP8, L4, 0.9) // (IN_TOK + OUT_TOK)
    for lim, name in ((30, "strict 30 ms"), (50, "standard 50 ms"), (100, "relaxed 100 ms")):
        a.axhline(lim, color=GREY, lw=0.7, ls=":")
        a.text(1, lim + 1.3, name, fontsize=7.2, color=GREY, ha="left", va="bottom")
    a.axvline(kv_c, color=GREEN, lw=1.0, ls="-.")
    a.text(kv_c - 2, 121, f"KV pool full\nat {kv_c} requests", fontsize=7.2, color=GREEN, ha="right", va="top")
    for gpu, col, mk in ((L4, ORANGE, "o"), (L4C, BLUE, "s")):
        for lim in (30, 50):
            n = int(bs[np.argmax(np.array([decode_step_s(FP8, gpu, int(k), CTX_AVG) * 1e3 for k in bs]) > lim)] - 1)
            a.plot([n], [decode_step_s(FP8, gpu, n, CTX_AVG) * 1e3], mk, color=col, ms=4.8, mec="#333333", mew=0.5, zorder=5)
            a.text(n + 1.5, decode_step_s(FP8, gpu, n, CTX_AVG) * 1e3 - (6 if gpu is L4 else 8.5), f"C={n}", fontsize=7.0, color=col)
    a.set_xlim(0, 128)
    a.set_ylim(0, 125)
    a.set_xlabel("requests decoding together (batch)")
    a.set_ylabel("decode step time (ms)")
    a.set_title("(a) One decode step, context 2,052 tokens", fontsize=8.6)
    a.legend(loc="lower right", frameon=False, fontsize=7.4)

    T = np.logspace(np.log10(16), np.log10(16384), 200)
    for gpu, gc, name, col in ((L4, L4C, "L4", ORANGE), (L40S, L40SC, "L40S", BLUE)):
        floor = np.array([prefill_s(FP8, gpu, int(t)) / t * 1e3 for t in T])
        cal = np.array([prefill_s(FP8, gc, int(t)) / t * 1e3 for t in T])
        b.plot(T, floor, color=col, lw=1.8, label=f"{name} datasheet roofline")
        b.plot(T, cal, color=col, lw=1.4, ls="--", label=f"{name} at 16.9 % of the peak")
    b.plot([256], [PREFILL_MS_TOK], "*", color=RED, ms=11, mec="#333333", mew=0.5, zorder=6)
    b.annotate("L4 measured\n0.197 ms", (256, PREFILL_MS_TOK), xytext=(700, 0.45), fontsize=7.2, color=RED, ha="left",
               arrowprops=dict(arrowstyle="-", lw=0.6, color=RED))
    b.plot([256], [0.0634], "*", color=RED, ms=11, mec="#333333", mew=0.5, zorder=6)
    b.annotate("L40S measured\n0.063 ms", (256, 0.0634), xytext=(1300, 0.105), fontsize=7.2, color=RED, ha="left",
               arrowprops=dict(arrowstyle="-", lw=0.6, color=RED))
    ridge = L4.flops_fp8 / L4.bw_bytes_s / 2
    b.axvline(ridge, color=GREY, lw=0.7, ls=":")
    b.text(ridge * 1.07, 1.3, f"ridge {ridge:.0f} tokens", fontsize=7.2, color=GREY, va="top")
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_xlim(16, 16384)
    b.set_ylim(0.0012, 1.4)
    b.set_xlabel("prompt tokens in one pass (chunk size)")
    b.set_ylabel("prefill time per token (ms)")
    b.set_title("(b) Prefill, FP8 weights", fontsize=8.6)
    b.legend(loc="lower right", frameon=False, fontsize=6.4, handlelength=1.6)
    save(fig, "fig-ch04-decode-prefill.png")


# ---- 3. memory of one L4 and the KV pool ------------------------------------------------------------------------------------
def fig_memory():
    w = FP8.weight_bytes_total / 1e9
    kv = FP8.kv_bytes_per_token
    pool_gb = POOL_TOKENS * kv / 1e9
    rest = L4.mem_bytes / 1e9 - w - pool_gb
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.9, 3.2), gridspec_kw={"width_ratios": [1.0, 1.35], "wspace": 0.32})
    bottom = 0
    for label, val, col, hatch in [("weights (FP8)", w, "#F4B183", "////"), ("KV pool (FP8)", pool_gb, "#BDD7EE", ""), ("rest", rest, "#EEEEEE", "..")]:
        a.bar([0], [val], bottom=bottom, color=col, edgecolor="#333333", hatch=hatch, width=0.5, lw=0.9)
        a.text(0, bottom + val / 2, f"{label}\n{val:.1f} GB", ha="center", va="center", fontsize=7.6, bbox=dict(fc="white", ec="none", pad=1.5))
        bottom += val
    a.set_xlim(-0.5, 0.5)
    a.set_ylim(0, L4.mem_bytes / 1e9)
    a.set_xticks([])
    a.set_ylabel("GB of the 24 GB")
    a.grid(False)
    a.set_title("(a) One L4, SGLang, FP8 weights + FP8 KV", fontsize=8.4)
    n = np.arange(0, 121)
    ctx = IN_TOK + OUT_TOK
    kv_bf = BF16.kv_bytes_per_token
    b.plot(n, n * ctx * kv_bf / 1e9, color=BLUE, lw=1.9, label=f"bf16 KV, {kv_bf:,.0f} B per token")
    b.plot(n, n * ctx * kv / 1e9, color=ORANGE, lw=1.9, ls="--", label=f"FP8 KV, {kv:,.0f} B per token")
    b.axhline(pool_gb, color=GREY, lw=0.9, ls="-.")
    b.text(2, pool_gb + 0.5, f"KV pool {pool_gb:.1f} GB", fontsize=7.4, color=GREY)
    full = POOL_TOKENS / ctx
    b.plot([full], [pool_gb], "o", color=ORANGE, ms=5, mec="#333333")
    b.annotate(f"pool of {POOL_TOKENS:,} tokens\nfull at {full:.0f} requests", (full, pool_gb), xytext=(116, 7), fontsize=7.4, ha="right",
               arrowprops=dict(arrowstyle="-", lw=0.6, color=GREY))
    peak_gb = KV_PEAK_TOKENS * kv / 1e9
    b.plot([KV_PEAK_RUNNING], [peak_gb], "*", color=RED, ms=11, mec="#333333", mew=0.5, zorder=6)
    b.annotate(f"measured peak at 225 users:\n{KV_PEAK_RUNNING} running, about 22,000 tokens\n(11 % of the pool)", (KV_PEAK_RUNNING, peak_gb),
               xytext=(3, 24), fontsize=7.4, color=RED, ha="left", arrowprops=dict(arrowstyle="-", lw=0.6, color=RED))
    b.set_xlim(0, 120)
    b.set_ylim(0, 40)
    b.set_xlabel(f"requests in memory at once ({ctx:,} tokens each)")
    b.set_ylabel("KV cache (GB)")
    b.legend(loc="upper left", frameon=False, fontsize=7.4)
    b.set_title("(b) KV cache against the number of requests", fontsize=8.4)
    save(fig, "fig-ch04-kv-memory.png")


# ---- 4. (table only) users the paper model predicts per tier -----------------------------------------------------------------
def write_paper_users():
    parse_make_predict().to_csv(DATA / "ch04-make-predict.csv", index=False)


# ---- 5. paper model against measurement, standard tier first -----------------------------------------------------------------
def fig_paper_vs_measured():
    us = parse_users()
    us.to_csv(DATA / "ch04-users.csv", index=False)

    def val(cfg, model, tier):
        r = us[(us.config == cfg) & (us.model == model)].iloc[0]
        s = str(r[tier])
        return float(s.lstrip("<")), s.startswith("<")

    tiers = ["strict", "standard", "relaxed"]
    # measured (results-slo-table.md, final-capacity-summary.md): highest passing level and lowest failing level, SGLang
    meas = {"strict": (None, 150, None), "standard": (225, 260, "borderline"), "relaxed": (450, 560, None)}
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    w = 0.19
    spec = [("P0 paper", "paper model (datasheet)", ORANGE, ""), ("P1 calibrated Little", "+ two calibration numbers, Little's law", PINK, ""),
            ("P2 simulator", "calibrated queue simulator", GREEN, "")]
    for i, (key, lab, col, hatch) in enumerate(spec):
        for j, t in enumerate(tiers):
            v, lt = val("L4 FP8", key, t)
            xx = j + (i - 1.5) * w
            ax.bar(xx, v, width=w * 0.94, color=col, edgecolor="#333333", lw=0.8, label=lab if j == 0 else None, hatch=hatch)
            ax.text(xx, v * 1.12, ("<" if lt else "") + f"{v:,.0f}", ha="center", fontsize=6.9)
    for j, t in enumerate(tiers):
        xx = j + 1.5 * w
        hold, fail, note = meas[t]
        if hold is None:
            ax.annotate("", (xx, 60), (xx, 150), arrowprops=dict(arrowstyle="-|>", lw=1.2, color="#000000"))
            ax.text(xx, 175, "no level\npasses", ha="center", fontsize=6.6, va="bottom")
            continue
        ax.bar(xx, hold, width=w * 0.94, color="#222222", edgecolor="#222222", lw=0.8, label="measured edge" if j == 1 else None)
        ax.bar(xx, fail - hold, bottom=hold, width=w * 0.94, color="white", edgecolor="#222222", lw=0.8, hatch="////",
               label="measured: holds, then fails" if j == 1 else None)
        ax.text(xx, fail * 1.12, f"{hold}–{fail}", ha="center", fontsize=6.9, fontweight="bold")
    ax.set_yscale("log")
    ax.set_ylim(50, 8e4)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["strict", "standard", "relaxed"])
    ax.set_ylabel("users $U$ on one L4 (FP8 weights and KV)")
    ax.grid(axis="x", alpha=0)
    ax.legend(loc="upper center", frameon=False, fontsize=7.2, ncol=2)
    ax.set_yticks([100, 1000, 10000])
    save(fig, "fig-ch04-paper-vs-measured.png")


# ---- 6. calibration: datasheet against measured, and the L40S test (table only, Tables 4.6 and 4.9 of the chapter) ---------
def write_calibration():
    rows = [
        ("prefill ms per token", "L4", 0.0332, 0.197, 0.197, None),
        ("prefill ms per token", "L40S", 0.0110, 0.0634, 0.0651, 0.0414),
        ("idle TPOT ms", "L4", 13.8, 21.6, 21.6, None),
        ("idle TPOT ms", "L40S", 4.8, 9.9, 12.6, 12.1),
    ]
    pd.DataFrame(rows, columns=["quantity", "gpu", "datasheet", "measured_sglang_256", "calibrated_prediction", "other_measured"]).to_csv(
        DATA / "ch04-calibration.csv", index=False)
    # sanity check against the code that produced the datasheet column
    assert abs(prefill_s(FP8, L4, 10_000) / 10_000 * 1e3 - 0.0332) < 5e-4
    assert abs(decode_step_s(FP8, L4, 1, TPOT_IDLE_CTX) * 1e3 - 13.8) < 0.1


# ---- 7. the queue simulator --------------------------------------------------------------------------------------------------------
def fig_simulator():
    ab = parse_ablation()
    ab.to_csv(DATA / "ch04-ablation.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.8, 2.9))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 46)
    ax.axis("off")
    box(ax, 1, 31, 22, 12, "arrivals: Poisson,\nor the send times\nof a real run", fs=6.8)
    box(ax, 30, 31, 25, 12, "FIFO queue of prompts\n(prompt tokens left\nto prefill)", fs=6.8)
    box(ax, 75, 31, 24, 12, "running set: tokens\nleft and context of\neach running request", fs=6.8)
    arrow(ax, 24.5, 37, 28.5, 37)
    box(ax, 18, 14, 64, 11, "one iteration of the engine: up to 256 prompt tokens from the front\nof the queue, plus one new token for every running request", fc="#FFF7E6", fs=6.8)
    arrow(ax, 42, 30, 42, 26.2)
    arrow(ax, 70, 26.2, 83, 30)
    arrow(ax, 91, 30, 78, 26.2, ls="--")
    ax.text(72, 28, "", fontsize=6)
    ax.text(83.5, 19.5, "the last chunk of a\nprompt gives its first\ntoken; the request\njoins the running set", fontsize=6.2, ha="left", va="center", color="#333333", linespacing=1.3)
    ax.text(1, 10, "an iteration with a chunk of $T$ prompt tokens takes", fontsize=6.6, va="top")
    ax.text(1, 7, "max( compute of $T$ tokens at 16.9 % of the peak,\n       one read of the weights )\n+ KV reads of the running requests", fontsize=6.3, va="top", linespacing=1.4)
    ax.text(64, 10, "with no prompt waiting it is one decode step", fontsize=6.6, va="top")
    ax.text(64, 7, "of the whole running set: datasheet\nroofline + 7.8 ms", fontsize=6.3, va="top", linespacing=1.4)
    save(fig, "fig-ch04-simulator.png")


# ---- 8. replay of the measured arrivals ---------------------------------------------------------------------------------------------
def fig_replay():
    rp = parse_replay()
    rp.to_csv(DATA / "ch04-replay.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.9), gridspec_kw={"wspace": 0.42, "width_ratios": [1.2, 1.2, 1.0]})
    att = pd.read_csv(DATA / "ch01-attainment.csv")
    # (a) L4 SGLang: measured (8a levels), replay of the same arrivals, Poisson arrivals (users.txt section F)
    a = axes[0]
    s = rp[(rp.gpu == "L4") & (rp.engine == "SGLang") & (rp.tier == "standard")].sort_values("U")
    poisson = {150: 0.904, 225: 0.859, 600: 0.428, 750: 0.112, 900: 0.000}  # results/analysis/predict/users.txt, section F
    a.plot(s.U, s.meas, "o-", color="#222222", lw=1.3, ms=4.5, label="measured")
    a.plot(s.U, s.sim, "s--", color=GREEN, lw=1.3, ms=4.2, label="simulator, same arrivals")
    a.plot(list(poisson), list(poisson.values()), "^:", color=PINK, lw=1.2, ms=4.2, label="simulator, Poisson")
    other = att[(att.layout == "1xL4") & (~att.session.isin(["8a"]))]
    a.plot(other.users, other.standard, "o", mfc="white", mec="#222222", ms=4.5, label="measured in other runs")
    a.axhline(0.9, color=GREY, lw=0.8, ls=":")
    a.set_xlim(100, 950)
    a.set_ylim(-0.03, 1.03)
    a.set_xlabel("users $U$")
    a.set_ylabel("standard attainment")
    a.set_title("(a) 1 × L4, SGLang", fontsize=8.4)
    # (b) L40S SGLang
    b = axes[1]
    s = rp[(rp.gpu == "L40S") & (rp.engine == "SGLang") & (rp.tier == "standard")].sort_values("U")
    poisson40 = {450: 1.000, 900: 0.999, 1350: 0.986}
    later = pd.DataFrame({"U": [1434, 1518, 1687, 2025], "att": [0.914, 0.849, 0.733, 0.000]})  # results-slo-table.md, runs 10a
    b.plot(s.U, s.meas, "o-", color="#222222", lw=1.3, ms=4.5, label="measured")
    b.plot(s.U, s.sim, "s--", color=GREEN, lw=1.3, ms=4.2, label="simulator, same arrivals")
    b.plot(list(poisson40), list(poisson40.values()), "^:", color=PINK, lw=1.2, ms=4.2, label="simulator, Poisson")
    b.plot(later.U, later.att, "o", mfc="white", mec="#222222", ms=4.5, label="measured in other runs")
    b.axvline(1906, color=GREEN, lw=1.0, ls="-.")
    b.text(1880, 0.35, "simulated\nedge 1,906", fontsize=6.6, color=GREEN, ha="right")
    b.axhline(0.9, color=GREY, lw=0.8, ls=":")
    b.set_xlim(300, 2150)
    b.set_ylim(-0.03, 1.03)
    b.set_xlabel("users $U$")
    b.set_title("(b) 1 × L40S, SGLang", fontsize=8.4)
    b.xaxis.set_major_formatter(lambda x, _: f"{x:,.0f}")
    h, l = a.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=7.2, bbox_to_anchor=(0.4, -0.17))
    # (c) parity of the replay for every run, level and tier
    c = axes[2]
    for gpu, col, mk in (("L4", ORANGE, "o"), ("L40S", BLUE, "s")):
        d = rp[rp.gpu == gpu]
        c.plot(d.meas, d.sim, mk, color=col, ms=3.8, alpha=0.85, mec="#333333", mew=0.3, label=gpu)
    c.plot([0, 1], [0, 1], color=GREY, lw=0.8)
    c.set_xlim(-0.02, 1.02)
    c.set_ylim(-0.02, 1.02)
    c.set_aspect("equal")
    c.set_xlabel("measured attainment")
    c.set_ylabel("replayed attainment")
    c.set_title("(c) all runs, levels, tiers", fontsize=8.4)
    c.legend(loc="upper left", frameon=False, fontsize=7)  # lower right covered an L4 point
    save(fig, "fig-ch04-replay.png")
    err = rp.assign(d=(rp.sim - rp.meas).abs())
    print(err.groupby("gpu").d.agg(["max", "mean", "count"]))


# ---- 9. scaling to other model sizes -------------------------------------------------------------------------------------------------
def fig_scaling():
    sc = parse_scale()
    sc.to_csv(DATA / "ch04-scale.csv", index=False)
    names = {"qwen3-4b": "4B", "qwen3-8b": "8B", "qwen3-14b": "14B", "qwen3-32b": "32B", "qwen3-30b-a3b (MoE)": "30B-A3B (MoE)"}
    models = list(names)
    gpus = ["L4", "L40S"]
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.9), gridspec_kw={"wspace": 0.12})
    from matplotlib.colors import LogNorm

    def draw(ax, key, title, fmt, norm, cmap, special):
        mat = np.full((len(models), 2), np.nan)
        for i, m in enumerate(models):
            for j, g in enumerate(gpus):
                r = sc[(sc.model == m) & (sc.gpu == g)].iloc[0]
                v = special(r)[0]
                mat[i, j] = v if v is not None else np.nan
        ax.imshow(np.ma.masked_invalid(mat), cmap=cmap, norm=norm, aspect="auto")
        for i, m in enumerate(models):
            for j, g in enumerate(gpus):
                r = sc[(sc.model == m) & (sc.gpu == g)].iloc[0]
                v, txt = special(r)
                if v is None:
                    ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fc="#DDDDDD", ec="white", hatch="///", lw=0.5))
                ax.text(j, i, txt, ha="center", va="center", fontsize=7.4, color="#111111",
                        bbox=dict(fc="white", ec="none", alpha=0.7, pad=1.0))
        ax.set_xticks(range(2))
        ax.set_xticklabels(gpus)
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels([names[m] for m in models] if key == 0 else [], fontsize=7.8)
        ax.set_title(title, fontsize=8.2)
        ax.grid(False)
        for s_ in ax.spines.values():
            s_.set_visible(False)
        ax.tick_params(length=0)

    def tpot(r):
        return (r.idle_tpot_ms, f"{r.idle_tpot_ms:.0f}") if r.fits else (None, "no fit")

    def ttft(r):  # chunks of 256 tokens: 4,096 x the per-token time of a chunk (scale.txt's "TTFT 4k" is one pass, lower for the MoE)
        t = r.prefill_ms_tok * 4096 / 1e3
        return (t, f"{t:.1f}") if r.fits else (None, "no fit")

    def users(r):
        if not r.fits:
            return None, "no fit"
        s = r.std_users
        if s.startswith("<"):
            return 30.0, s
        if s.startswith("0"):
            return 1.0, "0"
        return float(s), f"{int(float(s)):,}"

    from matplotlib.colors import TwoSlopeNorm
    draw(axes[0], 0, "(a) idle TPOT (ms)\nlimit 50", tpot, TwoSlopeNorm(vmin=5, vcenter=50, vmax=120), "RdYlGn_r", tpot)
    draw(axes[1], 1, "(b) 4,096-token prompt alone,\nchunks of 256 (s), limit 2", ttft, TwoSlopeNorm(vmin=0.1, vcenter=2.0, vmax=4.0), "RdYlGn_r", ttft)
    draw(axes[2], 2, "(c) simulated standard\nusers", users, LogNorm(vmin=1, vmax=2500), "YlGn", users)
    save(fig, "fig-ch04-scaling.png")


if __name__ == "__main__":
    fig_roofline()
    fig_decode_prefill()
    fig_memory()
    write_paper_users()
    fig_paper_vs_measured()
    write_calibration()
    fig_simulator()
    fig_replay()
    fig_scaling()

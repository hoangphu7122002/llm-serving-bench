"""Chapter 1 figures. Re-draw with:  python3 docs/report/figures/src/ch01_figs.py   (after ch01_extract.py)

Inputs : docs/report/figures/data/ch01-attainment.csv and ch01-capacity.csv (see data/SOURCES.txt) and the constants below,
         each with its source. No GPU number is invented: sketches use only the numbers named in the comments.
Outputs: docs/report/figures/fig-ch01-*.png
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import yaml
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from style import DATA, REPO, plt, save

# ---- constants, with sources ------------------------------------------------------------------------------------
HW = yaml.safe_load((REPO / "configs" / "hardware.yaml").read_text())["L4"]  # 24 GB, 300 GB/s, 121 / 242 TFLOPS
SLO = yaml.safe_load((REPO / "configs" / "slo.yaml").read_text())["tiers"]  # strict / standard / relaxed
PARAMS = 4_022_468_096  # configs/models.yaml, qwen3-4b
KV_BF16 = 2 * 36 * 8 * 128 * 2  # bytes per token: K and V x 36 layers x 8 KV heads x head dim 128 x 2 B (note 12 section 5)
KV_FP8 = KV_BF16 // 2
POOL_TOKENS = 199_770  # KV pool of one L4, SGLang FP8 + FP8 KV log (note 20)
IN_TOK, OUT_TOK = 2004, 96  # mean prompt and answer of the assistant-mix as sent (note 12)
PREFILL_S_PER_TOK = 0.197e-3  # measured on an empty L4, FP8, chunk 256 (note 12 section 4)
TPOT_IDLE_S = 21.6e-3  # idem
BLUE, ORANGE, GREEN, PINK, GREY, RED = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#666666", "#B2182B"


def box(ax, x, y, w, h, text, fc="#F2F2F2", ec="#333333", fs=7.4, bold=False, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8", fc=fc, ec=ec, lw=0.9, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, x1, y1, x2, y2, style="-|>", ls="-", color="#333333", rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=9, lw=0.9, color=color, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}"))


# ---- 2. one request on an empty L4 --------------------------------------------------------------------------------
def fig_timeline():
    ttft = IN_TOK * PREFILL_S_PER_TOK
    n_gap = OUT_TOK - 1
    total = ttft + n_gap * TPOT_IDLE_S
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.6, 3.9), gridspec_kw={"height_ratios": [1, 1.15], "hspace": 0.55})
    # top: the whole request
    a1.set_xlim(0, total * 1.02)
    a1.set_ylim(0, 3)
    a1.axis("off")
    a1.add_patch(Rectangle((0, 0.9), ttft, 1.0, fc="#F4B183", ec="#333333", lw=0.9, hatch="////"))
    a1.add_patch(Rectangle((ttft, 0.9), total - ttft, 1.0, fc="#BDD7EE", ec="#333333", lw=0.9))
    a1.text(ttft / 2, 1.4, "prefill", ha="center", va="center", fontsize=8, fontweight="bold", backgroundcolor="#FFFFFF")
    a1.text((ttft + total) / 2, 1.4, f"decode: {n_gap} more tokens, one per step", ha="center", va="center", fontsize=8)
    a1.annotate("", xy=(0, 2.45), xytext=(ttft, 2.45), arrowprops=dict(arrowstyle="<->", lw=0.9))
    a1.text(ttft / 2, 2.62, f"TTFT = {ttft:.3f} s", ha="center", fontsize=8, fontweight="bold")
    a1.annotate("", xy=(0, 0.35), xytext=(total, 0.35), arrowprops=dict(arrowstyle="<->", lw=0.9))
    a1.text(total / 2, 0.02, f"end-to-end time R = {total:.2f} s", ha="center", va="top", fontsize=8)
    a1.plot([ttft, ttft], [0.9, 1.9], color="#B2182B", lw=1.6)
    a1.text(ttft + 0.03, 2.1, "first token", fontsize=7.5, color="#B2182B")
    a1.set_title(f"One request of mean size ({IN_TOK:,} prompt, {OUT_TOK} output tokens) on an empty L4", fontsize=8.5, loc="left")
    # bottom: zoom on the first decode steps
    a2.set_xlim(ttft - 0.012, ttft + 6 * TPOT_IDLE_S + 0.012)
    a2.set_ylim(0, 2.1)
    a2.set_yticks([])
    a2.set_xlabel("time since the request arrived (s)")
    a2.grid(False)
    for s in ("left",):
        a2.spines[s].set_visible(False)
    t = ttft
    for k in range(6):
        a2.add_patch(Rectangle((t, 0.7), TPOT_IDLE_S, 0.7, fc="#BDD7EE", ec="#333333", lw=0.8))
        a2.text(t + TPOT_IDLE_S / 2, 1.05, "one step", ha="center", va="center", fontsize=6.6)
        t += TPOT_IDLE_S
        a2.plot([t], [1.4], marker="v", color="#B2182B", ms=5)
        a2.text(t, 1.68, f"token {k + 2}", ha="center", fontsize=7, color="#B2182B")
    a2.plot([ttft], [1.4], marker="v", color="#B2182B", ms=5)
    a2.text(ttft, 1.68, "token 1", ha="center", fontsize=7, color="#B2182B")
    a2.annotate("", xy=(ttft + TPOT_IDLE_S, 0.4), xytext=(ttft + 2 * TPOT_IDLE_S, 0.4), arrowprops=dict(arrowstyle="<->", lw=0.9))
    a2.text(ttft + 1.5 * TPOT_IDLE_S, 0.12, f"TPOT = {TPOT_IDLE_S * 1000:.1f} ms", ha="center", fontsize=8, fontweight="bold", va="center")
    a2.set_title("Zoom on the first decode steps (each box is one step that produces one token)", fontsize=8.5, loc="left")
    save(fig, "fig-ch01-request-timeline.png")


# ---- 3. roofline sketch for the L4 (not used in chapter 1 any more; kept for chapters 2 and 4; its FP8 ridge is drawn at 807 on a bf16 token axis) ----------------------------------------------------------------------------------
def fig_roofline():
    bw = HW["bw_gb_s"] * 1e9
    bf, f8 = HW["tflops_bf16"] * 1e12, HW["tflops_fp8"] * 1e12
    ridge_bf = bf / bw
    ridge_f8 = f8 / bw
    x = np.logspace(-0.3, 4, 400)
    fig, ax = plt.subplots(figsize=(6.6, 3.7))
    ax.plot(x, np.minimum(bw * x, bf) / 1e12, color=BLUE, lw=2, label=f"bf16 roof: {HW['tflops_bf16']} TFLOPS")
    ax.plot(x, np.minimum(bw * x, f8) / 1e12, color=ORANGE, lw=2, ls="--", label=f"FP8 roof: {HW['tflops_fp8']} TFLOPS")
    ax.axvline(ridge_bf, color=BLUE, lw=0.8, ls=":")
    ax.axvline(ridge_f8, color=ORANGE, lw=0.8, ls=":")
    ax.text(ridge_bf * 0.93, 6, f"ridge {ridge_bf:.0f}", color=BLUE, fontsize=7.5, rotation=90, va="bottom", ha="right")
    ax.text(ridge_f8 * 1.07, 6, f"ridge {ridge_f8:.0f}", color=ORANGE, fontsize=7.5, rotation=90, va="bottom", ha="left")
    pts = [
        (1, "decode,\nbatch 1", "right", 1.5),
        (16, "decode,\nbatch 16", "right", 1.5),
        (256, "prefill chunk\nof 256 tokens", "right", 1.35),
        (IN_TOK, f"prefill of a\n{IN_TOK:,}-token prompt", "right", 1.0),
    ]
    for i, (a, label, ha, dy) in enumerate(pts):
        y = min(bw * a, bf) / 1e12
        ax.plot([a], [y], "o", color=GREY if i < 2 else RED, ms=6, mec="#333333", zorder=5)
        if i < 2:
            ax.annotate(label, (a, y), xytext=(a * 2.2, y * 2.6 if i == 0 else y * 0.5), fontsize=7.8, ha="left", va="center",
                        arrowprops=dict(arrowstyle="-", lw=0.6, color=GREY))
        elif i == 2:
            ax.annotate(label, (a, y), xytext=(a / 6, y * 2.4), fontsize=7.8, ha="center", va="center",
                        arrowprops=dict(arrowstyle="-", lw=0.6, color=GREY))
        else:
            ax.annotate(label, (a, y), xytext=(6500, 45), fontsize=7.8, ha="center", va="center",
                        arrowprops=dict(arrowstyle="-", lw=0.6, color=GREY))
    ax.text(1.4, 25, "memory-bound:\nthe 300 GB/s of memory\nsets the speed", fontsize=8, color=GREY, va="center")
    ax.text(3500, 16, "compute-bound:\nthe tensor cores\nset the speed", fontsize=8, color=GREY, va="center", ha="center")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.5, 2e4)
    ax.set_ylim(0.15, 600)
    ax.set_xlabel("arithmetic intensity (FLOP per byte of weights read = tokens per pass, bf16)")
    ax.set_ylabel("attainable speed (TFLOPS)")
    ax.legend(loc="lower right", frameon=False)
    save(fig, "fig-ch01-roofline.png")


# ---- 4. (not used in chapter 1 any more; kept for chapters 2 and 5) memory: weights, KV pool, KV per request -----------------------------------------------------------------
def fig_memory():
    w_fp8 = PARAMS / 1e9
    w_bf16 = 2 * PARAMS / 1e9
    pool_gb = POOL_TOKENS * KV_FP8 / 1e9
    rest = HW["mem_gb"] - w_fp8 - pool_gb
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 3.1), gridspec_kw={"width_ratios": [1.05, 1.15], "wspace": 0.35})
    # (a) split of the 24 GB in the best configuration
    left = 0
    for label, val, col, hatch in [("weights\n(FP8)", w_fp8, "#F4B183", "////"), ("KV cache pool\n(FP8)", pool_gb, "#BDD7EE", ""), ("rest", rest, "#EEEEEE", "..")]:
        a.bar([0], [val], bottom=left, color=col, edgecolor="#333333", hatch=hatch, width=0.5, lw=0.9)
        a.text(0.0, left + val / 2, f"{label}\n{val:.1f} GB", ha="center", va="center", fontsize=7.6, bbox=dict(fc="white", ec="none", pad=1.5))
        left += val
    a.set_xlim(-0.5, 0.5)
    a.set_ylim(0, HW["mem_gb"])
    a.set_xticks([])
    a.set_ylabel("GB of the L4's 24 GB")
    a.grid(False)
    a.set_title("One L4, FP8 weights + FP8 KV", fontsize=8.5)
    # (b) KV of n concurrent requests of the mean size
    n = np.arange(0, 121)
    ctx = IN_TOK + OUT_TOK
    b.plot(n, n * ctx * KV_BF16 / 1e9, color=BLUE, lw=2, label=f"bf16 KV ({KV_BF16 // 1024} KiB per token)")
    b.plot(n, n * ctx * KV_FP8 / 1e9, color=ORANGE, lw=2, ls="--", label=f"FP8 KV ({KV_FP8 // 1024} KiB per token)")
    b.axhline(w_bf16, color=BLUE, lw=0.8, ls=":")
    b.text(118, w_bf16 + 0.4, f"bf16 weights {w_bf16:.1f} GB", ha="right", fontsize=7.5, color=BLUE)
    b.axhline(pool_gb, color=GREY, lw=0.8, ls="-.")
    b.text(2, pool_gb + 0.4, f"KV pool {pool_gb:.1f} GB", ha="left", fontsize=7.5, color=GREY)
    n_full = pool_gb * 1e9 / (ctx * KV_FP8)
    b.plot([n_full], [pool_gb], "o", color=ORANGE, ms=5, mec="#333333")
    b.annotate(f"pool full at\n{n_full:.0f} requests", (n_full, pool_gb), xytext=(n_full - 8, 4.2), fontsize=7.5, ha="right",
               arrowprops=dict(arrowstyle="-", lw=0.6, color=GREY))
    b.set_xlim(0, 120)
    b.set_ylim(0, 26)
    b.set_xlabel(f"requests in memory at once ({ctx:,} tokens each)")
    b.set_ylabel("KV cache (GB)")
    b.legend(loc="upper left", frameon=False, fontsize=7.6)
    b.set_title("KV cache grows with the number of requests", fontsize=8.5)
    save(fig, "fig-ch01-memory.png")


# ---- 5. SLO tiers in the (TTFT, TPOT) plane, chat limits and the doubled TTFT of rag and code ---------------------------
def fig_tiers():
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.3), sharey=True, gridspec_kw={"wspace": 0.06})
    cols = {"relaxed": "#E8F1E4", "standard": "#DDEBF7", "strict": "#FCE4D6"}
    ls = {"relaxed": ":", "standard": "--", "strict": "-"}
    ttft_a = IN_TOK * PREFILL_S_PER_TOK
    ttft_b = 7686 * PREFILL_S_PER_TOK  # 7,686 tokens: the maximum shared by 145,651 azure-code requests (chapter 3)
    y0 = TPOT_IDLE_S * 1000
    for ax, (title, factor) in zip(axes, [("chat: TTFT limits as in the table", 1), ("rag and code: TTFT limit doubled", 2)]):
        for name in ("relaxed", "standard", "strict"):
            t = SLO[name]
            w = t["ttft_s"] * factor
            ax.add_patch(Rectangle((0, 0), w, t["tpot_s"] * 1000, fc=cols[name], ec="#333333", lw=1.4, ls=ls[name]))
            ms = t["tpot_s"] * 1000
            if name == "strict":  # narrow box: three short lines at the bottom, below the two markers
                ax.text(0.04 * w + 0.01, 2, f"{name}\n{w:g} s\n{ms:g} ms", ha="left", va="bottom", fontsize=6.4, linespacing=1.15)
            else:
                ax.text(0.04 * w + 0.01, ms - 2, f"{name}\n{w:g} s, {ms:g} ms", ha="left", va="top", fontsize=7.4, linespacing=1.2)
        ax.plot([ttft_a], [y0], "o", color=RED, ms=7, mec="#333333", zorder=6, label=f"prompt {IN_TOK:,} tokens (mean)")
        ax.plot([ttft_b], [y0], "s", color=RED, ms=7, mec="#333333", zorder=6, label="prompt 7,686 tokens")
        ax.set_xlim(0, 4.2)
        ax.set_ylim(0, 108)
        ax.set_xlabel("time to first token, TTFT (s)")
        ax.set_title(title, fontsize=8.4)
    axes[0].set_ylabel("time per output token, TPOT (ms)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False, fontsize=7.4)  # below the panels: inside, it covered a region boundary
    save(fig, "fig-ch01-slo-tiers.png")


# ---- 6. closed-loop user model --------------------------------------------------------------------------------------
def fig_closed_loop():
    R, Z, n = 10, 30, 8
    fig = plt.figure(figsize=(6.8, 3.2))
    ax = fig.add_axes([0.0, 0.0, 0.34, 0.93])
    ax.set_xlim(0, 36)
    ax.set_ylim(0, 40)
    ax.axis("off")
    box(ax, 4, 30, 26, 7, "user reads and thinks\n(think time Z)", fc="#FFFFFF", fs=7.6)
    box(ax, 4, 17, 26, 7, "user sends a request", fc="#DDEBF7", fs=7.6)
    box(ax, 4, 4, 26, 7, "request in flight: user waits\nfor the answer (response time R)", fc="#FCE4D6", fs=7.6)
    arrow(ax, 17, 29.6, 17, 24.8)
    arrow(ax, 17, 16.6, 17, 11.8)
    arrow(ax, 30.8, 7.5, 33.5, 7.5, style="-")
    arrow(ax, 33.5, 7.5, 33.5, 33.5, style="-")
    arrow(ax, 33.5, 33.5, 30.8, 33.5)
    ax2 = fig.add_axes([0.43, 0.17, 0.55, 0.62])
    for i in range(n):
        off = i * (R + Z) / n
        for k in range(-1, 3):
            s = off + k * (R + Z)
            ax2.barh(i, R, left=s, height=0.62, color="#F4B183", edgecolor="#333333", lw=0.6, hatch="////")
            ax2.barh(i, Z, left=s + R, height=0.62, color="#FFFFFF", edgecolor="#999999", lw=0.5)
    ax2.axvline(60, color="#B2182B", lw=1.4)
    ax2.set_xlim(0, 120)
    ax2.set_ylim(-0.6, n - 0.4)
    ax2.set_yticks(range(n))
    ax2.set_yticklabels([f"user {i + 1}" for i in range(n)], fontsize=7.2)
    ax2.invert_yaxis()
    ax2.set_xlabel("time (s)")
    ax2.grid(False)
    ax2.set_title(f"{n} users, R = {R} s (hatched), Z = {Z} s (white)\nred line: 2 requests are in flight at any instant (8 x 10/40 = 2)", fontsize=8.2, loc="left")
    save(fig, "fig-ch01-closed-loop.png")


# ---- 7. standard attainment against load -----------------------------------------------------------------------------
def fig_attainment():
    df = pd.read_csv(DATA / "ch01-attainment.csv")
    style = {"1xL4": (BLUE, "o", "-"), "2xL4 length-aware": (ORANGE, "s", "--"), "4xL4 2 long + 2 short": (GREEN, "^", "-.")}
    pretty = {"1xL4": "1 \u00d7 L4", "2xL4 length-aware": "2 \u00d7 L4, length-aware", "4xL4 2 long + 2 short": "4 \u00d7 L4, 2 long + 2 short"}
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 3.2), sharey=True, gridspec_kw={"wspace": 0.08})
    for name, g in df.groupby("layout", sort=False):
        col, mk, ls = style[name]
        n = int(g.gpus.iloc[0])
        for ax, x in ((a, g.users), (b, g.users / n)):
            ax.errorbar(x, g.standard, yerr=g.standard_sd.fillna(0), color=col, marker=mk, ls=ls, lw=1.4, ms=5, capsize=2.5, label=pretty[name])
    for ax in (a, b):
        ax.axhline(0.90, color=RED, lw=1.1)
        ax.set_xscale("log")
        ax.set_ylim(0, 1.03)
    a.text(105, 0.915, "pass line 0.90", color=RED, fontsize=7.5, va="bottom")
    a.set_xlim(100, 3000)
    b.set_xlim(100, 1200)
    a.set_xlabel("users U")
    b.set_xlabel("users U per GPU")
    a.set_ylabel("standard-tier attainment")
    b.legend(loc="lower left", frameon=False, fontsize=7.6)  # the right panel's lower left is empty; in the left panel the legend hit the 1 x L4 line
    b.tick_params(labelleft=False)
    for ax in (a, b):
        ax.set_xticks([100, 200, 500, 1000, 2000] if ax is a else [100, 200, 400, 800])
        ax.set_xticklabels(["100", "200", "500", "1,000", "2,000"] if ax is a else ["100", "200", "400", "800"])
        ax.minorticks_off()
    save(fig, "fig-ch01-attainment.png")


# ---- 8. (not used in chapter 1 any more) headline: users at the standard edge per layout, per GPU, per $/h -------------------------------------------
def fig_capacity():
    cap = pd.read_csv(DATA / "ch01-capacity.csv")
    usd = cap.usd_per_gpu_hour.iloc[0]
    names = ["1 x L4", "2 x L4", "4 x L4"]
    panels = [
        ("users at the standard edge", cap.holds, cap.fails),
        ("users per GPU", cap.holds / cap.gpus, cap.fails / cap.gpus),
        (f"users per \\$/h (L4 at \\${usd:.2f}/h)", cap.holds / (cap.gpus * usd), cap.fails / (cap.gpus * usd)),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.9), gridspec_kw={"wspace": 0.42})
    cols = [BLUE, ORANGE, GREEN]
    for ax, (title, hold, fail) in zip(axes, panels):
        for i, (h, f) in enumerate(zip(hold, fail)):
            ax.bar(i, h, color=cols[i], edgecolor="#333333", lw=0.9, width=0.62)
            ax.bar(i, f - h, bottom=h, color="#FFFFFF", edgecolor="#333333", lw=0.9, hatch="////", width=0.62)
            ax.text(i, h / 2, f"{h:,.0f}", ha="center", va="center", fontsize=7.0, fontweight="bold", color="#FFFFFF" if i != 1 else "#000000")
        ax.set_xticks(range(3))
        ax.set_xticklabels(names, fontsize=7.8)
        ax.set_title(title, fontsize=8.2)
        ax.set_ylim(0, max(fail) * 1.08)
        ax.grid(axis="x", alpha=0)
    save(fig, "fig-ch01-capacity.png")


# ---- 9. the study as a pipeline, with chapters ----------------------------------------------------------------------
def fig_roadmap():
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 70)
    ax.axis("off")
    box(ax, 1, 60, 98, 7, "Chapter 2  background: prefill and decode, KV cache, engines, related work", fc="#FFFFFF", fs=7.2, ls="--")
    steps = [
        ("1 Resources", "2-4 L4, 24 GB,\n300 GB/s each", "Chapter 1"),
        ("2 Workload", "49.1 M requests, 3 classes,\nthink time", "Chapter 3"),
        ("3 Paper model", "roofline, KV bytes,\nLittle's law", "Chapter 4"),
        ("4 Measurement", "capacity search: users\nper SLO tier on 1 L4", "Chapter 5"),
        ("5 Optimisation", "FP8, chunking, engines,\n2-4 GPUs, LoRA, KV reuse", "Chapters 5 to 7"),
        ("6 System", "gateway, scaler, Batch API,\nreal-GPU checks, cost", "Chapters 8 and 9"),
    ]
    w = 29.5
    pos = [(1, 37), (35.2, 37), (69.5, 37), (1, 13), (35.2, 13), (69.5, 13)]
    for i, ((t, d, c), (x, y)) in enumerate(zip(steps, pos)):
        box(ax, x, y, w, 17, "", fc="#E2F0D9" if i >= 2 else "#F2F2F2")
        ax.text(x + w / 2, y + 13.2, t, ha="center", va="center", fontsize=8, fontweight="bold")
        ax.text(x + w / 2, y + 7.6, d, ha="center", va="center", fontsize=6.9, linespacing=1.3)
        ax.text(x + w / 2, y + 2.6, c, ha="center", va="center", fontsize=7.2, style="italic")
    for i in (0, 1, 3, 4):
        x, y = pos[i]
        arrow(ax, x + w + 0.4, y + 8.5, x + w + 4.8, y + 8.5)
    # row break: from step 3 down to step 4
    ax.plot([69.5 + w / 2, 69.5 + w / 2], [37, 31.5], color="#333333", lw=0.9)
    ax.plot([69.5 + w / 2, 1 + w / 2], [31.5, 31.5], color="#333333", lw=0.9)
    arrow(ax, 1 + w / 2, 31.5, 1 + w / 2, 30.4)
    # feedback: measurement explains the gap to the paper model
    ax.text(50, 33.9, "the second row starts with the measurement, which is compared with the paper model of step 3", ha="center", va="center", fontsize=6.6, style="italic",
            bbox=dict(fc="white", ec="none", pad=1))
    box(ax, 1, 1, 98, 7, "Chapter 10  discussion, limits, answers to the research questions", fc="#FFFFFF", fs=7.2, ls="--")
    save(fig, "fig-ch01-study-map.png")


if __name__ == "__main__":
    for f in (fig_timeline, fig_roofline, fig_memory, fig_tiers, fig_closed_loop, fig_attainment, fig_capacity, fig_roadmap):
        f()

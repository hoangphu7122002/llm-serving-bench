"""Chapter 6 figures. Re-draw with (from docs/report/figures/src):
    python ch06_extract.py && python ch06_figs.py

Inputs : docs/report/figures/data/ch06-attainment.csv and ch06-edges.csv (ch06_extract.py, from docs/results/results-slo-table.md),
         and the constants below, each with its note and section. Sketches use only the numbers named in the comments.
Outputs: docs/report/figures/fig-ch06-*.png
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle
from matplotlib.lines import Line2D

from style import DATA, plt, save

BLUE, ORANGE, GREEN, PINK, YELLOW, SKY, GREY, RED = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#666666", "#B2182B"
ATT = pd.read_csv(DATA / "ch06-attainment.csv")
EDGES = pd.read_csv(DATA / "ch06-edges.csv")

# ---- constants, with sources -------------------------------------------------------------------------------------------
# note 16 section 9.3 (18s, 1 long + 3 short, U=800) and 9.5 (18e U=800, 18g U=1200; 2 long + 2 short): router-side TTFT, seconds
TTFT_GROUPS = pd.DataFrame(
    [
        # layout, U, group, replica, requests, p50, p90
        ("1 long + 3 short", 800, "long", 0, 328, 1.45, 16.5),
        ("1 long + 3 short", 800, "short", 1, 386, 0.18, 0.55),
        ("1 long + 3 short", 800, "short", 2, 362, 0.22, 0.66),
        ("1 long + 3 short", 800, "short", 3, 362, 0.25, 0.64),
        ("2 long + 2 short", 800, "long", 0, 189, 0.93, 1.79),
        ("2 long + 2 short", 800, "long", 1, 140, 0.84, 1.84),
        ("2 long + 2 short", 800, "short", 2, 558, 0.24, 0.70),
        ("2 long + 2 short", 800, "short", 3, 550, 0.22, 0.64),
        ("2 long + 2 short", 1200, "long", 0, 257, 1.10, 2.65),
        ("2 long + 2 short", 1200, "long", 1, 236, 1.09, 3.13),
        ("2 long + 2 short", 1200, "short", 2, 821, 0.25, 0.69),
        ("2 long + 2 short", 1200, "short", 3, 802, 0.27, 0.72),
    ],
    columns=["layout", "users", "group", "replica", "requests", "ttft_p50_s", "ttft_p90_s"],
)
# note 08 section 2 (U=450, 1 seed, 10 min) with the standard-tier values of results-slo-table.md (sessions 4i, 6b-6f, 6g)
LORA_450 = pd.DataFrame(
    [
        ("no LoRA\n(4i)", 0.785), ("r16\nx 1", 0.650), ("r16\nx 16", 0.637),
        ("r16\nx 64", 0.644), ("r64\nx 16", 0.563), ("r16 x 64\nuniform", 0.560),
    ],
    columns=["config", "standard"],
)
# note 08 section 7 (sessions 13a-13d, 8a as no-LoRA reference; 1 seed each) via results-slo-table.md
LORA_KNEE = pd.DataFrame(
    [
        ("no LoRA (8a)", 150, 0.898), ("no LoRA (8a)", 225, 0.956),
        ("r16 x 16 Zipf (13a)", 150, 0.870), ("r16 x 16 Zipf (13a)", 225, 0.925),
        ("r64 x 16 Zipf (13b)", 150, 0.847), ("r64 x 16 Zipf (13b)", 225, 0.882),
        ("r16 x 64 uniform, 8 slots (13c)", 150, 0.879), ("r16 x 64 uniform, 8 slots (13c)", 225, 0.876),
        ("r16 x 64 uniform, 16 slots (13d)", 150, np.nan), ("r16 x 64 uniform, 16 slots (13d)", 225, 0.817),
    ],
    columns=["config", "users", "standard"],
)
PREFILL_MS_PER_TOK = 0.197  # measured on an empty L4, FP8, chunk 256 (note 12 section 4)
MEAN_PROMPT_TOK = 2004  # mean prompt of the assistant mix (note 12)
THINK_S = 351.5  # mean think time (Chapter 3)

LAYOUT_STYLE = {  # colour, marker, linestyle
    "1xL4": (GREY, "o", "-"),
    "2xL4 round robin": (ORANGE, "s", "--"),
    "2xL4 length-aware": (BLUE, "o", "-"),
    "2xL4 length-aware, thr 4000": (SKY, "^", ":"),
    "2xL4 TP=2": (GREEN, "D", "-."),
    "2xL4 PD 1P+1D": (PINK, "v", "--"),
    "2xL4 PD 1P+1D, chunk 2048": (YELLOW, "P", "--"),
}


def box(ax, x, y, w, h, text, fc="#F2F2F2", ec="#333333", fs=7.4, bold=False, ls="-", hatch=None, lw=0.9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=0.6", fc=fc, ec=ec, lw=lw, ls=ls, hatch=hatch))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", linespacing=1.25,
            bbox=dict(fc="white", ec="none", pad=1.5, alpha=0.92) if hatch else None)


def arrow(ax, x1, y1, x2, y2, style="-|>", ls="-", color="#333333", rad=0.0, lw=0.9):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=9, lw=lw, color=color, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}"))


def panel(ax, title, xmax=60, ymax=40):
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.axis("off")
    ax.set_title(title, fontsize=8.6, loc="left", fontweight="bold")


# ---- 1. the four ways of splitting a model over GPUs -------------------------------------------------------------------
def fig_splits():
    fig, axs = plt.subplots(2, 2, figsize=(6.8, 5.2), gridspec_kw={"hspace": 0.18, "wspace": 0.08})
    # (a) replicas
    a = axs[0, 0]
    panel(a, "(a) Replicas")
    box(a, 1, 17, 11, 6, "requests", fc="#FFFFFF")
    box(a, 19, 17, 11, 6, "router", fc="#FFFFFF")
    box(a, 38, 27, 20, 7, "GPU 0\nwhole model", fc="#DCE9F5")
    box(a, 38, 6, 20, 7, "GPU 1\nwhole model", fc="#DCE9F5")
    arrow(a, 13, 20, 18, 20)
    arrow(a, 31, 21.5, 37, 29.5)
    arrow(a, 31, 18.5, 37, 10.5)
    a.text(30, 3.0, "each request goes to one GPU;\nno traffic between the GPUs", fontsize=7.2, ha="center", va="center")
    # (b) tensor parallel
    b = axs[0, 1]
    panel(b, "(b) Tensor parallelism")
    box(b, 3, 24, 22, 10, "GPU 0\nhalf of every\nweight matrix", fc="#DCF0E6")
    box(b, 35, 24, 22, 10, "GPU 1\nother half of\nevery matrix", fc="#DCF0E6")
    arrow(b, 26, 31, 34, 31, style="<|-|>")
    arrow(b, 26, 27, 34, 27, style="<|-|>")
    b.text(30, 36.6, "all-reduce, 2 per layer", fontsize=7.2, ha="center")
    box(b, 14, 8, 32, 6, "one request, one queue", fc="#FFFFFF")
    arrow(b, 14, 23, 25, 15.5, ls=":")
    arrow(b, 46, 23, 35, 15.5, ls=":")
    b.text(30, 2.5, "both GPUs work on every request", fontsize=7.2, ha="center")
    # (c) prefill / decode split
    c = axs[1, 0]
    panel(c, "(c) Prefill/decode split")
    box(c, 2, 20, 20, 9, "GPU 0\nprefill only", fc="#F8E4D4", hatch="////")
    box(c, 40, 20, 18, 9, "GPU 1\ndecode only", fc="#DCE9F5")
    arrow(c, 23, 24.5, 39, 24.5, lw=1.4)
    c.text(31, 28, "KV cache of the\nprompt, 72 KiB\nper token", fontsize=7.0, ha="center", va="bottom")
    box(c, 2, 5, 12, 6, "requests", fc="#FFFFFF")
    arrow(c, 8, 12, 10, 19)
    arrow(c, 49, 19, 49, 12.5)
    c.text(49, 9.5, "answer tokens", fontsize=7.2, ha="center")
    # (d) expert parallel
    d = axs[1, 1]
    panel(d, "(d) Expert parallelism (MoE)")
    box(d, 2, 14, 11, 12, "token\n+ layer\nrouter", fc="#FFFFFF")
    box(d, 27, 29, 31, 7, "GPU 0: experts 1-64", fc="#EFE0EA")
    box(d, 27, 5, 31, 7, "GPU 1: experts 65-128", fc="#EFE0EA")
    arrow(d, 14, 22, 26, 31.5)
    arrow(d, 14, 18, 26, 9.5)
    d.text(42.5, 20.5, "8 of 128 experts\nanswer each token", fontsize=7.2, ha="center", va="center")
    save(fig, "fig-ch06-splits.png")


# ---- 2. the layouts that were measured ----------------------------------------------------------------------------------
def fig_layouts():
    fig, axs = plt.subplots(1, 3, figsize=(6.8, 3.9), gridspec_kw={"wspace": 0.04})
    # 2xL4 length-aware
    a = axs[0]
    panel(a, "2 × L4, length-aware", xmax=44, ymax=52)
    box(a, 16, 43, 12, 5, "router", fc="#FFFFFF", fs=7.4)
    box(a, 2, 23, 18, 12, "GPU 0\nlong\n(>= 3,000\ntokens)", fc="#F8E4D4", fs=7.0, hatch="////")
    box(a, 24, 23, 18, 12, "GPU 1\nshort\n(< 3,000\ntokens)", fc="#DCE9F5", fs=7.0)
    arrow(a, 19, 42, 11, 37)
    arrow(a, 25, 42, 33, 37)
    a.text(22, 12, "29 % of requests and\n~60 % of prompt tokens\ngo to the long GPU", fontsize=6.8, ha="center", va="center")
    a.text(22, 2.5, "edge 640 users", fontsize=7.4, ha="center", fontweight="bold")
    # 4xL4 2+2
    b = axs[1]
    panel(b, "4 × L4, 2 long + 2 short", xmax=44, ymax=52)
    box(b, 16, 43, 12, 5, "router", fc="#FFFFFF", fs=7.4)
    for i, x in enumerate((1, 11.5)):
        box(b, x, 23, 9, 12, f"GPU {i}\nlong", fc="#F8E4D4", fs=6.2, hatch="////")
    for i, x in enumerate((23.5, 34)):
        box(b, x, 23, 9, 12, f"GPU {i+2}\nshort", fc="#DCE9F5", fs=6.2)
    arrow(b, 18, 42, 5.5, 37)
    arrow(b, 19.5, 42, 16, 37)
    arrow(b, 24.5, 42, 28, 37)
    arrow(b, 26, 42, 38.5, 37)
    b.text(22, 12, "least-loaded GPU\ninside each group", fontsize=6.8, ha="center", va="center")
    b.text(22, 2.5, "edge 1,200 users", fontsize=7.4, ha="center", fontweight="bold")
    # PD 2P+2D
    c = axs[2]
    panel(c, "4 × L4, PD 2P + 2D", xmax=44, ymax=52)
    box(c, 16, 43, 12, 5, "router", fc="#FFFFFF", fs=7.4)
    for i, x in enumerate((6, 27)):
        box(c, x, 29, 11, 8, f"GPU {i}\nprefill", fc="#F8E4D4", fs=6.8, hatch="////")
    for i, x in enumerate((6, 27)):
        box(c, x, 14, 11, 8, f"GPU {i+2}\ndecode", fc="#DCE9F5", fs=6.8)
    arrow(c, 19, 42, 11.5, 38.5)
    arrow(c, 25, 42, 32.5, 38.5)
    arrow(c, 11.5, 28, 11.5, 23.5, lw=1.4)
    arrow(c, 32.5, 28, 32.5, 23.5, lw=1.4)
    c.text(22, 25.6, "KV cache", fontsize=6.8, ha="center", va="center")
    c.text(22, 7.5, "prefill GPU hands the KV cache\nto a decode GPU", fontsize=6.6, ha="center", va="center")
    c.text(22, 2.5, "standard 0.000 at 1,500", fontsize=7.4, ha="center", fontweight="bold")
    save(fig, "fig-ch06-layouts.png")


# ---- 3. attainment against users, per layout ---------------------------------------------------------------------------
def fig_attainment():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 4.3), sharey=True, gridspec_kw={"wspace": 0.06})
    for name in ["2xL4 round robin", "2xL4 length-aware", "2xL4 length-aware, thr 4000", "2xL4 TP=2", "2xL4 PD 1P+1D", "2xL4 PD 1P+1D, chunk 2048"]:
        d = ATT[ATT.layout == name].sort_values("users")
        col, mk, ls = LAYOUT_STYLE[name]
        a1.errorbar(d.users, d.standard, yerr=d.standard_sd.fillna(0), color=col, marker=mk, ls=ls, lw=1.3, ms=4.5, capsize=2.5,
                    label=name.replace("2xL4 ", "").replace("length-aware, thr 4000", "length-aware, thr 4,000").replace("PD 1P+1D, chunk 2048", "PD 1P+1D, chunk 2,048"))
    a1.set_title("2 × L4 layouts", fontsize=9)
    a1.set_xlabel("users $U$")
    a1.set_ylabel("standard-tier attainment")
    a1.set_xlim(0, 1150)
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=6.8, ncol=2, frameon=False)
    series = {
        "2 long + 2 short": ("4xL4 2 long + 2 short", BLUE, "o", "-"),
        "1 long + 3 short": ("4xL4 1 long + 3 short", ORANGE, "s", "none"),
        "2+2, sticky": ("4xL4 2+2 sticky short group", GREEN, "D", "none"),
        "2+2, thr 4,000": ("4xL4 2+2, thr 4000", SKY, "^", "none"),
        "2+2, admission": ("4xL4 2+2 admission control", PINK, "v", "none"),
        "PD 2P+2D": ("4xL4 PD 2P+2D", YELLOW, "P", "none"),
    }
    for lab, (name, col, mk, ls) in series.items():
        d = ATT[ATT.layout == name].sort_values("users")
        a2.errorbar(d.users, d.standard, yerr=d.standard_sd.fillna(0), color=col, marker=mk, ls=ls, lw=1.3, ms=5, capsize=2.5, label=lab)
    a2.set_title("4 × L4 layouts", fontsize=9)
    a2.set_xlabel("users $U$")
    a2.set_xlim(0, 2500)
    a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=6.8, ncol=2, frameon=False)
    for ax in (a1, a2):
        ax.axhline(0.90, color=RED, lw=1.0, ls="--")
        ax.set_ylim(-0.03, 1.03)
    a1.text(1140, 0.915, "0.90", color=RED, fontsize=7, ha="right")
    save(fig, "fig-ch06-attainment.png")


# ---- 4. users per GPU and per dollar-hour -----------------------------------------------------------------------------
def fig_per_gpu():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 2.9), gridspec_kw={"wspace": 0.28})
    labels = ["1 × L4", "2 × L4\nlength-\naware", "4 × L4\n2 long +\n2 short"]
    x = np.arange(3)
    for ax, hold, fail, ylab in ((a1, EDGES.per_gpu_holds, EDGES.per_gpu_fails, "users per GPU"), (a2, EDGES.per_usd_h_holds, EDGES.per_usd_h_fails, "users per USD of GPU rent per hour")):
        ax.bar(x, fail, color="white", edgecolor="#333333", hatch="////", lw=0.8, width=0.6, label="lowest level that fails")
        ax.bar(x, hold, color=[GREY, BLUE, BLUE], edgecolor="#333333", lw=0.8, width=0.6, label="highest level that holds")
        for xi, h, f in zip(x, hold, fail):
            ax.text(xi, h - 8, f"{h:,.0f}", ha="center", va="top", color="white", fontsize=8.5, fontweight="bold")
            ax.text(xi, f + 6, f"{f:,.0f}", ha="center", va="bottom", fontsize=7.8)
        ax.set_xticks(x, labels, fontsize=7.8)
        ax.set_ylabel(ylab)
        ax.set_ylim(0, max(fail) * 1.3)
        ax.grid(axis="x", visible=False)
    a1.legend(loc="upper left", fontsize=7, frameon=False)
    save(fig, "fig-ch06-per-gpu.png")


# ---- 5. routing comparison --------------------------------------------------------------------------------------------
def fig_routing():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 3.3), gridspec_kw={"wspace": 0.22, "width_ratios": [1, 1.25]})

    def get(layout, u):
        r = ATT[(ATT.layout == layout) & (ATT.users == u)].iloc[0]
        return r.standard, (0 if np.isnan(r.standard_sd) else r.standard_sd), int(r.seeds)

    names = [("round robin", "2xL4 round robin", ORANGE, ""), ("length-aware, 3,000", "2xL4 length-aware", BLUE, ""), ("length-aware, 4,000", "2xL4 length-aware, thr 4000", SKY, "")]
    w = 0.26
    for j, (lab, key, col, _) in enumerate(names):
        for i, u in enumerate((520, 800)):
            m, sd, ns = get(key, u)
            a1.bar(i + (j - 1) * w, m, w * 0.92, yerr=sd if ns == 3 else None, color=col, edgecolor="#333333", lw=0.7, hatch="" if ns == 3 else "////", capsize=2.5,
                   label=lab if i == 0 else None)
            a1.text(i + (j - 1) * w, m + (sd if ns == 3 else 0) + 0.02, f"{m:.3f}", ha="center", fontsize=6.6, rotation=90, va="bottom")
    a1.axhline(0.90, color=RED, lw=1.0, ls="--")
    a1.set_xticks([0, 1], ["520 users", "800 users"])
    a1.set_ylim(0.6, 1.08)
    a1.set_ylabel("standard-tier attainment")
    a1.set_title("2 × L4: three routing rules", fontsize=9)
    a1.legend(loc="upper right", fontsize=6.6, frameon=True, framealpha=0.9, ncol=1, bbox_to_anchor=(1.0, 0.99))
    a1.grid(axis="x", visible=False)
    # 4xL4
    groups = [("800 users", [("1 long\n+ 3\nshort", "4xL4 1 long + 3 short", 800, ORANGE), ("2 long\n+ 2\nshort", "4xL4 2 long + 2 short", 800, BLUE)]),
              ("1,500 users (2 long + 2 short)", [("least-\nloaded", "4xL4 2 long + 2 short", 1500, BLUE), ("sticky\nshort\ngroup", "4xL4 2+2 sticky short group", 1500, GREEN),
                         ("thres-\nhold\n4,000", "4xL4 2+2, thr 4000", 1500, SKY), ("admis-\nsion\ncontrol", "4xL4 2+2 admission control", 1500, PINK)])]
    xpos, ticks, tl = 0, [], []
    for gname, items in groups:
        start = xpos
        for lab, key, u, col in items:
            m, sd, ns = get(key, u)
            a2.bar(xpos, m, 0.8, color=col, edgecolor="#333333", lw=0.7, hatch="////")
            a2.text(xpos, m + 0.015, f"{m:.3f}", ha="center", fontsize=6.6, rotation=90, va="bottom")
            ticks.append(xpos)
            tl.append(lab)
            xpos += 1
        a2.text((start + xpos - 1) / 2, 1.045, gname, ha="center", fontsize=7.2, fontweight="bold", color="#222222")
        xpos += 0.8
    a2.axhline(0.90, color=RED, lw=1.0, ls="--")
    a2.set_xticks(ticks, tl, fontsize=6.6)
    a2.set_ylim(0.6, 1.08)
    a2.set_title("4 × L4: layout and routing variants", fontsize=9)
    a2.grid(axis="x", visible=False)
    a2.set_yticklabels([])
    a1.set_xlabel("plain bar: mean of three seeds (error bar = sd); hatched: one seed", fontsize=6.6)
    save(fig, "fig-ch06-routing.png")


# ---- 6. TTFT per replica group ---------------------------------------------------------------------------------------
def fig_ttft_groups():
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    cases = [("1 long + 3 short", 800), ("2 long + 2 short", 800), ("2 long + 2 short", 1200)]
    w = 0.17
    pos = 0.0
    xt, xl = [], []
    for lay, u in cases:
        d = TTFT_GROUPS[(TTFT_GROUPS.layout == lay) & (TTFT_GROUPS.users == u)]
        for grp, col in (("long", ORANGE), ("short", BLUE)):
            g = d[d.group == grp]
            # request-weighted mean of the replicas' p50 and p90 of the group is not a percentile: show each replica
            for k, (_, r) in enumerate(g.iterrows()):
                x = pos + k * w * 2.2
                ax.bar(x, r.ttft_p50_s, w, color=col, edgecolor="#333333", lw=0.6)
                ax.bar(x + w, r.ttft_p90_s, w, color=col, edgecolor="#333333", lw=0.6, hatch="////", alpha=0.85)
                ax.text(x + w / 2, max(r.ttft_p90_s, 0.04) * 1.12, f"{r.ttft_p90_s:.2f}" if r.ttft_p90_s < 10 else f"{r.ttft_p90_s:.1f}", ha="center", fontsize=6.2)
            pos += len(g) * w * 2.2 + 0.1
        xt.append(pos - 0.1 - (len(d) * w * 2.2) / 2 - 0.05)
        xl.append(f"{lay}\n{u:,} users")
        pos += 0.55
    ax.set_yscale("log")
    ax.set_ylim(0.1, 40)
    ax.set_yticks([0.1, 1, 10], ["0.1", "1", "10"])
    ax.axhline(1.0, color=RED, lw=1.0, ls="--")
    ax.set_xticks(xt, xl, fontsize=7.6)
    ax.set_ylabel("TTFT at the router (s, log scale)")
    ax.grid(axis="x", visible=False)
    ax.legend(handles=[Patch(fc=ORANGE, ec="#333", label="long replica (>= 3,000 tokens)"), Patch(fc=BLUE, ec="#333", label="short replica"),
                       Patch(fc="white", ec="#333", label="plain = p50"), Patch(fc="white", ec="#333", hatch="////", label="hatched = p90"), Line2D([0], [0], color=RED, ls="--", label="1 s (chat TTFT limit, standard)")],
              loc="upper right", fontsize=6.8, ncol=2, frameon=True, framealpha=0.9)
    save(fig, "fig-ch06-ttft-groups.png")


# ---- 7. PD: one prefill queue --------------------------------------------------------------------------------------
def fig_pd():
    fig = plt.figure(figsize=(6.8, 3.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1], wspace=0.28)
    a = fig.add_subplot(gs[0])
    a.set_xlim(0, 60)
    a.set_ylim(0, 40)
    a.axis("off")
    a.set_title("(a) 1P + 1D: where requests wait", fontsize=8.6, loc="left", fontweight="bold")
    # queue of waiting prompts in front of the prefill GPU (block width ~ prompt length)
    widths = [3, 9, 4, 14, 3, 6, 11, 4]
    x = 2
    a.text(1, 36.5, "waiting for prefill (block width = prompt length)", fontsize=7.0)
    for i, wd in enumerate(widths):
        a.add_patch(Rectangle((x, 28), wd, 6, fc="#F8E4D4" if wd > 8 else "#DCE9F5", ec="#333333", lw=0.7, hatch="////" if wd > 8 else None))
        x += wd + 0.6
    a.text(2, 25.6, "hatched = long prompt", fontsize=6.6, color="#333333")
    box(a, 2, 11, 25, 8, "GPU 0 prefill\none request at a time", fc="#F8E4D4", fs=7.2, hatch="////")
    box(a, 36, 11, 21, 8, "GPU 1 decode", fc="#DCE9F5", fs=7.2)
    arrow(a, 28, 15, 35.5, 15, lw=1.3)
    a.text(31.7, 18.6, "KV", fontsize=6.8, ha="center")
    arrow(a, 15, 24.0, 15, 20.5)
    a.text(2, 6.5, "measured: KV transfer ~ 0.03 s (router log);\nprefill wait: median 0.9-4 s at 400-520 users,\n85-315 s from 800 users", fontsize=6.6, va="center")
    # (b) modelled prefill GPU load against measured attainment
    b = fig.add_subplot(gs[1])
    u = np.linspace(0, 1250, 100)
    busy = u * (MEAN_PROMPT_TOK / THINK_S) * PREFILL_MS_PER_TOK / 1000.0
    b.plot(u, busy, color=GREY, lw=1.4, label="modelled busy share of the\nprefill GPU (left axis)")
    b.axhline(1.0, color=GREY, lw=0.8, ls=":")
    b.set_xlabel("users $U$")
    b.set_ylabel("modelled busy share")
    b.set_ylim(0, 1.4)
    b.set_xlim(0, 1250)
    b2 = b.twinx()
    b2.spines["right"].set_visible(True)
    b2.grid(False)
    for name, col, mk in (("2xL4 PD 1P+1D", PINK, "v"), ("2xL4 PD 1P+1D, chunk 2048", YELLOW, "P")):
        d = ATT[ATT.layout == name]
        b2.plot(d.users, d.standard, color=col, marker=mk, ls="--", lw=1.2, ms=5, label="measured standard, " + ("chunk 256" if "chunk" not in name else "chunk 2,048"))
    b2.set_ylim(0, 1.05)
    b2.set_ylabel("measured standard")
    h1, l1 = b.get_legend_handles_labels()
    h2, l2 = b2.get_legend_handles_labels()
    b.legend(h1 + h2, l1 + l2, loc="upper center", fontsize=6.6, frameon=False, bbox_to_anchor=(0.5, -0.17))
    b.set_title("(b) modelled load and measured result", fontsize=8.6, loc="left", fontweight="bold")
    save(fig, "fig-ch06-pd.png")


# ---- 8. multi-LoRA cost ---------------------------------------------------------------------------------------------
def fig_lora():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 3.3), gridspec_kw={"wspace": 0.25, "width_ratios": [1.15, 1]})
    cols = [GREY, BLUE, BLUE, BLUE, ORANGE, ORANGE]
    a1.bar(np.arange(len(LORA_450)), LORA_450.standard, color=cols, edgecolor="#333333", lw=0.7, hatch="////", width=0.7)
    for i, v in enumerate(LORA_450.standard):
        a1.text(i, v + 0.012, f"{v:.3f}", ha="center", fontsize=7)
    a1.set_xticks(np.arange(len(LORA_450)), LORA_450.config, fontsize=7.0)
    a1.set_ylim(0, 0.95)
    a1.set_ylabel("standard-tier attainment")
    a1.set_title("450 users (above the edge)", fontsize=9)
    a1.set_xlabel("rank r x number of adapters; Zipf traffic unless marked", fontsize=6.8)
    a1.grid(axis="x", visible=False)
    configs = list(dict.fromkeys(LORA_KNEE.config))
    style = {configs[0]: (GREY, "o", "-"), configs[1]: (BLUE, "o", "-"), configs[2]: (ORANGE, "s", "--"), configs[3]: (GREEN, "D", "-."), configs[4]: (PINK, "v", ":")}
    for cfg in configs:
        d = LORA_KNEE[LORA_KNEE.config == cfg]
        col, mk, ls = style[cfg]
        a2.plot(d.users, d.standard, color=col, marker=mk, ls=ls, lw=1.3, ms=5, label=cfg)
    a2.axhline(0.90, color=RED, lw=1.0, ls="--")
    a2.set_xticks([150, 225])
    a2.set_xlim(135, 240)
    a2.set_ylim(0.70, 0.98)
    a2.set_xlabel("users $U$")
    a2.set_title("near the edge (1 seed each)", fontsize=9)
    a2.legend(loc="lower center", fontsize=6.2, frameon=True, framealpha=0.9)
    save(fig, "fig-ch06-lora.png")


# ---- 9. summary heat-map ----------------------------------------------------------------------------------------------
def fig_heatmap():
    rows = ["1xL4", "2xL4 round robin", "2xL4 length-aware", "2xL4 length-aware, thr 4000", "2xL4 TP=2", "2xL4 PD 1P+1D", "2xL4 PD 1P+1D, chunk 2048",
            "2xL4 MoE 30B-A3B (TP=2)", "4xL4 1 long + 3 short", "4xL4 2 long + 2 short", "4xL4 2+2 sticky short group", "4xL4 2+2, thr 4000",
            "4xL4 2+2 admission control", "4xL4 PD 2P+2D"]
    names = ["1 × L4", "2 × L4 round robin", "2 × L4 length-aware", "2 × L4 length-aware, thr 4,000", "2 × L4 TP=2", "2 × L4 PD 1P+1D",
             "2 × L4 PD 1P+1D, chunk 2,048", "2 × L4 MoE 30B-A3B", "4 × L4 1 long + 3 short", "4 × L4 2 long + 2 short", "4 × L4 2+2 sticky",
             "4 × L4 2+2 thr 4,000", "4 × L4 2+2 admission", "4 × L4 PD 2P+2D"]
    cols_v = [80, 150, 200, 225, 260, 300, 320, 375, 400, 450, 550, 560, 600]  # users per GPU that were measured
    M = np.full((len(rows), len(cols_v)), np.nan)
    SEEDS = np.zeros_like(M)
    PASS = np.zeros_like(M, dtype=bool)
    LAB = [[None] * len(cols_v) for _ in rows]
    for i, r in enumerate(rows):
        d = ATT[ATT.layout == r]
        for j, cv in enumerate(cols_v):
            s = d[d.users_per_gpu == cv].sort_values(["seeds", "users"])
            if len(s) == 0:
                continue
            x = s.iloc[-1]  # the row with the most seeds, then the largest load
            M[i, j] = x.standard
            SEEDS[i, j] = x.seeds
            sd = 0 if np.isnan(x.standard_sd) else x.standard_sd
            PASS[i, j] = (x.standard - sd) >= 0.90
            LAB[i][j] = f"{x.standard:.3f}"
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#F2F2F2")
    im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(len(rows)):
        for j in range(len(cols_v)):
            if LAB[i][j] is None:
                continue
            v = M[i, j]
            ax.text(j, i, LAB[i][j], ha="center", va="center", fontsize=6.2, fontweight="bold" if PASS[i, j] else "normal",
                    color="white" if v < 0.62 else "black")
            if SEEDS[i, j] == 3:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="#000000", lw=2.0))
    ax.set_xticks(range(len(cols_v)), [str(c) for c in cols_v], fontsize=7.4)
    ax.set_yticks(range(len(rows)), names, fontsize=7.6)
    ax.set_xlabel("users per GPU ($U$ divided by the number of L4)")
    ax.xaxis.set_label_position("bottom")
    ax.grid(False)
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(cols_v), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows), 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.2)
    ax.tick_params(which="minor", length=0)
    for y in (0.5, 7.5):
        ax.axhline(y, color="white", lw=3)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("standard-tier attainment")
    cb.ax.axhline(0.90, color="white", lw=1.5)
    save(fig, "fig-ch06-heatmap.png")


# ---- 10. flow diagrams: how a request moves (system design) -------------------------------------------------------------
MEAS, NOMEAS, QUEUE = "#DDEFE6", "#FFFFFF", "#F6D9D0"


def txt(ax, x, y, s, fs=6.8, **kw):
    ax.text(x, y, s, fontsize=fs, ha=kw.pop("ha", "center"), va=kw.pop("va", "center"), linespacing=1.25, **kw)


def fig_flow_routing():
    fig, ax = plt.subplots(figsize=(6.8, 3.9))
    panel(ax, "", xmax=110, ymax=68)
    ax.set_ylim(-6, 62)
    box(ax, 1, 31, 11, 8, "request\n(chat, rag,\ncode)", fs=6.6)
    box(ax, 17, 29, 23, 12, "router (gateway)\\nestimate prompt tokens\n= characters / 3.8\ncount requests in flight\nper replica".replace("\\n", "\n"), fs=6.4)
    box(ax, 47, 31, 19, 8, "prompt >= 3,000\ntokens ?", fc="#FFF4D6", fs=6.8, bold=True)
    box(ax, 76, 43, 21, 12, "long group\nleast loaded GPU\ninside the group", fc="#F8E4D4", fs=6.6, hatch="////")
    box(ax, 76, 15, 21, 12, "short group\nleast loaded GPU\ninside the group", fc="#DCE9F5", fs=6.6)
    box(ax, 100, 43, 9, 12, "engine\none GPU", fs=6.2)
    box(ax, 100, 15, 9, 12, "engine\none GPU", fs=6.2)
    arrow(ax, 12.6, 35, 16.4, 35)
    arrow(ax, 40.6, 35, 46.4, 35)
    arrow(ax, 62, 40, 75.4, 47, lw=1.1)
    arrow(ax, 62, 30, 75.4, 23, lw=1.1)
    arrow(ax, 97.6, 49, 99.4, 49)
    arrow(ax, 97.6, 21, 99.4, 21)
    txt(ax, 66, 47, "yes", fs=6.8, color="#333333", fontweight="bold")
    txt(ax, 66, 24, "no", fs=6.8, color="#333333", fontweight="bold")
    txt(ax, 86.5, 60.2, "optional admission check: group at its cap -> answer 503", fs=6.2, color=RED)
    txt(ax, 86.5, 11.6, "the engine's answer is streamed back through the router as it arrives", fs=6.2, color=GREY)
    # policies row
    txt(ax, 1, 7.4, "Policies of the router (green: measured in a run, white dashed: in the code only)", fs=6.8, ha="left", fontweight="bold")
    pol = [
        ("round robin\n0, 1, 0, 1...\n2 × L4", True),
        ("least loaded\nover all GPUs\nnot run alone", False),
        ("length-aware\nthreshold 3,000\n2 and 4 × L4", True),
        ("threshold 4,000\n2 and 4 × L4", True),
        ("sticky: same\nconversation, same\nshort GPU (4 × L4)", True),
        ("admission cap\n12 long, 16 short\n(4 × L4)", True),
    ]
    w, g = 16.6, 1.8
    for i, (t, m) in enumerate(pol):
        box(ax, 1 + i * (w + g), -4.6, w, 8.6, t, fc=MEAS if m else NOMEAS, ls="-" if m else "--", fs=5.6)
    save(fig, "fig-ch06-flow-routing.png")


def fig_flow_tp():
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    panel(ax, "", xmax=110, ymax=50)
    box(ax, 1, 20, 10, 10, "layer\ninput x\n(on both\nGPUs)", fs=6.2)
    for k, (y, name) in enumerate(((32, "GPU 0"), (8, "GPU 1"))):
        box(ax, 17, y, 20, 10, f"{name}\nattention:\nhalf of each\nweight matrix", fc="#DCF0E6", fs=6.2)
        box(ax, 62, y, 20, 10, f"{name}\nfeed-forward:\nhalf of each\nweight matrix", fc="#DCF0E6", fs=6.2)
        arrow(ax, 11.6, 25, 16.4, y + 5 + 0.0 * k)
    for x, n in ((42, "1"), (87, "2")):
        box(ax, x, 18, 14, 14, f"all-reduce {n}\nsum the two\npartial\nresults", fc="#FBE3B5", fs=6.0, bold=True)
        arrow(ax, x + 7, 31.4, x + 7, 31.4)
    for y in (37, 13):
        arrow(ax, 37.6, y, 41.4, 27 if y > 25 else 23)
        arrow(ax, 82.6, y, 86.4, 27 if y > 25 else 23)
        arrow(ax, 56.6, 27 if y > 25 else 23, 61.4, y)
    arrow(ax, 101.6, 25, 105, 25)
    txt(ax, 107.5, 25, "next\nlayer", fs=6.2)
    txt(ax, 55, 46.5, "one layer of Qwen3-4B on 2 × L4; the GPUs exchange data only in the two all-reduces", fs=6.6, fontweight="bold")
    txt(ax, 55, 1.4, "36 layers x 2 = 72 all-reduces per forward pass.  256-token chunk: 256 x 2,560 values in 16 bit = 1.31 MB per all-reduce, 72 x 1.31 = 94 MB per chunk over PCIe.", fs=6.0, color=GREY)
    save(fig, "fig-ch06-flow-tp.png")


def fig_flow_pd():
    fig, ax = plt.subplots(figsize=(6.8, 3.7))
    panel(ax, "", xmax=110, ymax=60)
    box(ax, 0.5, 38, 13, 10, "request\n2,004 prompt\ntokens (mean)", fs=5.8)
    box(ax, 19, 36, 19, 14, "router\npicks one prefill and\none decode GPU,\nadds bootstrap\nfields", fs=5.8)
    box(ax, 44, 38, 14, 10, "queue 1\nwait for the\nprefill GPU", fc=QUEUE, fs=6.0, hatch="////")
    box(ax, 64, 36, 19, 14, "prefill GPU\ncomputes the KV\ncache, chunks of\n256 tokens", fc="#F8E4D4", fs=6.0)
    box(ax, 87, 14, 22, 12, "KV transfer\n141 MiB, Mooncake\nover TCP, ~0.03 s", fc="#EFE0EA", fs=6.0, bold=True)
    box(ax, 66, 14, 14, 12, "queue 2\nwait for the\ntransfer, free\nKV pool", fc=QUEUE, fs=5.8, hatch="////")
    box(ax, 40, 14, 19, 12, "decode GPU\nKV pool, decode\nsteps of all\nrunning requests", fc="#DCE9F5", fs=6.0)
    box(ax, 19, 14, 15, 12, "router\nstreams the\ndecode answer\nback", fs=5.8)
    box(ax, 0.5, 14, 13, 12, "user\n(tokens)", fs=6.0)
    arrow(ax, 14.4, 43, 18.4, 43)
    arrow(ax, 38.6, 43, 43.4, 43)
    arrow(ax, 58.6, 43, 63.4, 43)
    arrow(ax, 83.6, 40, 96, 27, lw=1.3)
    arrow(ax, 86.4, 20, 80.6, 20, lw=1.3)
    arrow(ax, 65.4, 20, 59.6, 20)
    arrow(ax, 39.4, 20, 34.6, 20)
    arrow(ax, 18.4, 20, 14.4, 20)
    arrow(ax, 30, 35.4, 46, 26.6, ls=":")
    txt(ax, 22, 30.5, "same request goes to the decode\nGPU too; it fetches the KV cache", fs=5.6, color=GREY, ha="center")
    txt(ax, 55, 57, "where requests wait (run 16d): queue 1, median 0.9 to 4 s at 400 and 520 users, 85 to 315 s from 800 users", fs=6.0, color=RED, fontweight="bold")
    txt(ax, 55, 6, "queue 2: at the end of 16d, 72 to 77 requests waited for their transfer; decode KV pool 79 % full", fs=6.0, color=RED, fontweight="bold")
    txt(ax, 55, 1.6, "queue 1 is one line for all prompts, long and short", fs=6.0, color=GREY)
    save(fig, "fig-ch06-flow-pd.png")


def fig_flow_lora():
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    panel(ax, "", xmax=110, ymax=58)
    box(ax, 1, 38, 15, 10, "request with\nadapter id\n(lora_path in\nSGLang)", fs=6.0)
    box(ax, 22, 38, 17, 10, "scheduler\nbatch holds at most\n8 distinct\nadapters", fc="#FFF4D6", fs=6.0)
    box(ax, 45, 38, 20, 10, "adapter in a\nGPU slot ?", fc="#FFF4D6", fs=6.4, bold=True)
    box(ax, 71, 46, 20, 9, "yes: use the slot", fs=6.2, fc=MEAS)
    box(ax, 71, 25, 38, 17, "no: copy the adapter from CPU memory\n(all adapters live there) into a slot,\nevicting the least recently used one;\nthe request may wait for a slot", fc=QUEUE, fs=5.8)
    arrow(ax, 16.6, 43, 21.4, 43)
    arrow(ax, 39.6, 43, 44.4, 43)
    arrow(ax, 65.6, 46, 71.4, 49.5)
    arrow(ax, 65.6, 40, 70.4, 36)
    txt(ax, 69, 52.4, "", fs=6)
    # per-layer compute
    box(ax, 1, 3, 20, 14, "input x of one\nLoRA'd linear layer\n(q, k, v, o,\n36 layers)", fs=6.0)
    box(ax, 30, 11, 25, 8, "base weight: W x\n(FP8, one copy)", fc="#DCE9F5", fs=6.2)
    box(ax, 30, 0.2, 25, 8.5, "A x, then B (A x)\nsegmented kernel (csgmv):\neach token segment uses\nits own adapter", fc="#F8E4D4", fs=5.6)
    box(ax, 66, 5, 13, 8, "add:\ny = W x +\nB (A x)", fc="#FBE3B5", fs=6.0, bold=True)
    box(ax, 88, 5, 20, 8, "output y\nof the layer", fs=6.2)
    arrow(ax, 21.6, 12, 29.4, 15)
    arrow(ax, 21.6, 8, 29.4, 5)
    arrow(ax, 55.6, 15, 65.4, 11)
    arrow(ax, 55.6, 5, 65.4, 8)
    arrow(ax, 79.6, 9, 87.4, 9)
    txt(ax, 1, 21.5, "then, in every LoRA'd layer of the batch (adapters are in slots):", fs=6.2, ha="left", fontweight="bold")
    save(fig, "fig-ch06-flow-lora.png")


if __name__ == "__main__":
    for f in (fig_splits, fig_layouts, fig_attainment, fig_per_gpu, fig_routing, fig_ttft_groups, fig_pd, fig_lora, fig_heatmap, fig_flow_routing, fig_flow_tp, fig_flow_pd, fig_flow_lora):
        f()
    TTFT_GROUPS.to_csv(DATA / "ch06-ttft-groups.csv", index=False)
    LORA_450.assign(users=450).to_csv(DATA / "ch06-lora-450.csv", index=False)
    LORA_KNEE.to_csv(DATA / "ch06-lora-knee.csv", index=False)

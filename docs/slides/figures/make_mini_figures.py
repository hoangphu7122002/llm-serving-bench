"""Figures of docs/slides/mini-project.md, drawn large for a 1920x1080 slide.

Re-draw all:   .venv/bin/python docs/slides/figures/make_mini_figures.py
Inputs : results/traces/*.csv, docs/report/figures/data/*.csv (committed), and numbers copied by hand from a note or a
         CHANGELOG step; every hand-copied number carries its source in a comment next to it.
Outputs: docs/slides/figures/mini-*.png  (about 12 x 5.5 inch at 200 dpi, fonts 17-20 pt so they read on a slide)
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
TRACES = REPO / "results" / "traces"
DATA = REPO / "docs" / "report" / "figures" / "data"

RED, BLUE, SAGE, GOLD, GREY, INK = "#D73E33", "#3F6F8B", "#5F7535", "#C9A24A", "#8A8A8A", "#1A1A1A"
LIGHT = {"blue": "#E7EEF3", "sage": "#EEF3E4", "cream": "#FAF5E7", "red": "#FFEBEB"}
SRC_COLOR = {"azure-conv": BLUE, "azure-code": RED, "burstgpt": SAGE}
CLS_COLOR = {"chat": BLUE, "rag": GOLD, "code": SAGE}

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "font.size": 18,
        "axes.titlesize": 20,
        "axes.labelsize": 19,
        "xtick.labelsize": 17,
        "ytick.labelsize": 17,
        "legend.fontsize": 17,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
    }
)


def rows(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def save(fig, name: str) -> None:
    fig.savefig(HERE / f"mini-{name}.png")
    plt.close(fig)
    print("wrote", f"mini-{name}.png")


def bar_labels(ax, bars, fmt="{:.2f}", dy=0.012, fs=17, color=INK):
    for b in bars:
        h = b.get_height()
        ax.text(
            b.get_x() + b.get_width() / 2,
            h + dy,
            fmt.format(h),
            ha="center",
            va="bottom",
            fontsize=fs,
            color=color,
        )


# ------------------------------------------------------------------ data (slides 5 to 9)
def fig_lengths():
    """Slide 5: prompt-length CDF of the three traces (docs/report/figures/data/ch03-cdf.csv, in_tok)."""
    fig, ax = plt.subplots(figsize=(11, 5.8))
    for src in ("azure-conv", "azure-code", "burstgpt"):
        pts = [
            (float(r["x"]), float(r["cdf"]))
            for r in rows(DATA / "ch03-cdf.csv")
            if r["source"] == src and r["measure"] == "in_tok"
        ]
        ax.plot(*zip(*pts), color=SRC_COLOR[src], lw=3.2, label=src)
    ax.axvline(3000, color=INK, ls="--", lw=1.8)
    ax.text(3300, 0.22, "3,000 tokens", fontsize=17)
    ax.set_xscale("log")
    ax.set_xlim(10, 130000)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("prompt length (tokens, log scale)")
    ax.set_ylabel("share of requests below")
    ax.legend(loc="center right", frameon=False)
    save(fig, "lengths")


def fig_arrivals():
    """Slide 6: one day minute by minute (left) and the daily profile (right)."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.5, 6.0), gridspec_kw={"width_ratios": [1.15, 1]})
    mins = rows(DATA / "ch03-minutely-day3.csv")
    for src in ("azure-conv", "azure-code", "burstgpt"):
        pts = [(int(r["minute"]), int(r["requests"])) for r in mins if r["source"] == src]
        t0 = min(p[0] for p in pts)
        a.plot([(m - t0) / 60 for m, _ in pts], [v for _, v in pts], color=SRC_COLOR[src], lw=1.6, label=src)
    a.set_yscale("log")
    a.set_xlim(0, 24)
    a.set_xticks(range(0, 25, 6))
    a.set_xlabel("hour of day 3")
    a.set_ylabel("requests per minute (log)")
    a.set_title("One day, minute by minute")
    hourly = rows(DATA / "ch03-hourly.csv")
    for src in ("azure-conv", "azure-code", "burstgpt"):
        folded = [0.0] * 24
        for r in hourly:
            if r["source"] == src:
                folded[int(r["hour"]) % 24] += float(r["requests"])
        mean = sum(folded) / 24
        b.plot(range(24), [v / mean for v in folded], color=SRC_COLOR[src], lw=3.2, marker="o", ms=5)
    b.axhline(1, color=INK, lw=1.2)
    b.set_xticks(range(0, 24, 6))
    b.set_xlabel("hour of day (trace clock, all days folded)")
    b.set_ylabel("load / mean load")
    b.set_title("Daily profile")
    handles = [
        plt.Line2D([], [], color=SRC_COLOR[k], lw=3.2, label=k)
        for k in ("azure-conv", "azure-code", "burstgpt")
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout()
    save(fig, "arrivals")


def fig_classes():
    """Slide 7: class shares per source (results/traces/classes.csv)."""
    data = rows(TRACES / "classes.csv")
    order = [
        ("all", "pooled"),
        ("azure-conv", "azure-conv"),
        ("azure-code", "azure-code"),
        ("burstgpt", "burstgpt"),
    ]
    fig, ax = plt.subplots(figsize=(11, 5.6))
    for i, (key, label) in enumerate(order):
        total = sum(float(r["count"]) for r in data if r["source"] == key)
        left = 0.0
        for cls in ("chat", "rag", "code"):
            v = sum(float(r["count"]) for r in data if r["source"] == key and r["class"] == cls) / total * 100
            if v <= 0:
                continue
            ax.barh(
                i,
                v,
                left=left,
                color=CLS_COLOR[cls],
                edgecolor="white",
                height=0.62,
                label=cls if i == 0 else None,
            )
            if v >= 5:
                ax.text(
                    left + v / 2,
                    i,
                    f"{v + 1e-9:.1f} %",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=18,
                    fontweight="bold",
                )
            left += v
    ax.set_yticks(range(len(order)), [o[1] for o in order])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of requests (%)")
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.16), frameon=False)
    save(fig, "classes")


def fig_prefill_decode():
    """Slide 8: prefill share by tokens and by GPU time (class bars) and over the day (note 13 sec 1)."""
    shares = [r for r in rows(DATA / "ch03-pd-shares.csv") if r["variant"] == "bf16-datasheet"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.5, 6.0), gridspec_kw={"width_ratios": [1, 1]})
    classes = ["chat", "rag", "code"]
    tok = [float(next(r for r in shares if r["class"] == c)["prefill_token_share"]) * 100 for c in classes]
    tim = [float(next(r for r in shares if r["class"] == c)["prefill_time_share"]) * 100 for c in classes]
    x = range(len(classes))
    w = 0.38
    b1 = a.bar([i - w / 2 for i in x], tok, w, color=GREY, label="share of tokens")
    b2 = a.bar([i + w / 2 for i in x], tim, w, color=RED, label="share of GPU time")
    bar_labels(a, b1, "{:.0f}", dy=1.5, fs=17)
    bar_labels(a, b2, "{:.0f}", dy=1.5, fs=17)
    a.axhline(50, color=INK, ls="--", lw=1.4)
    a.set_xticks(list(x), classes)
    a.set_ylim(0, 135)
    a.set_ylabel("prefill share (%)")
    a.set_title("Prefill share, by class")
    a.legend(loc="upper center", ncol=2, frameon=False, fontsize=15)
    hourly = [r for r in rows(DATA / "ch03-pd-hourly.csv") if r["variant"] == "bf16-datasheet"]
    hrs = [int(r["hour"]) for r in hourly]
    b.plot(
        hrs,
        [float(r["pooled_token_share"]) * 100 for r in hourly],
        color=GREY,
        lw=3.2,
        label="share of tokens",
    )
    b.plot(
        hrs,
        [float(r["pooled_time_share"]) * 100 for r in hourly],
        color=RED,
        lw=3.2,
        label="share of GPU time",
    )
    b.axhline(50, color=INK, ls="--", lw=1.4)
    b.set_ylim(0, 135)
    b.set_xticks(range(0, 24, 6))
    b.legend(loc="upper center", ncol=2, frameon=False, fontsize=15)
    b.set_xlabel("hour of day (UTC)")
    b.set_title("Prefill share, over the day (all classes)")
    fig.tight_layout()
    save(fig, "prefill-decode")


def fig_engines():
    """Slide 9: median seconds per query and engine (docs/report/figures/data/ch03-engine-compare.csv = note 40 sec 3)."""
    data = rows(DATA / "ch03-engine-compare.csv")
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    queries = ["Q1", "Q2", "Q3"]
    engines = [("duckdb", "DuckDB", RED), ("polars", "Polars", BLUE), ("spark", "PySpark (local)", GREY)]
    w = 0.26
    for j, (key, label, color) in enumerate(engines):
        vals = [
            float(next(r for r in data if r["query"] == q and r["engine"] == key)["median_s"])
            for q in queries
        ]
        bars = ax.bar([i + (j - 1) * w for i in range(3)], vals, w, color=color, label=label)
        bar_labels(ax, bars, "{:.2f}", dy=0.06, fs=16)
    ax.set_xticks(
        range(3),
        ["Q1  percentiles\nof two columns", "Q2  requests\nper minute", "Q3  prefill share\nby hour"],
    )
    ax.set_ylabel("median wall time (s), 49 M rows")
    ax.set_ylim(0, 6)
    ax.legend(frameon=False, loc="upper center")
    save(fig, "engines")


# ------------------------------------------------------------------ paper model (slides 10 to 12)
def fig_roofline():
    """Slide 10: roofline of one L4 (configs/hardware.yaml: 300 GB/s, 121 TFLOPS bf16, 242 TFLOPS FP8)."""
    import numpy as np

    bw, peak16, peak8 = 300e9, 121e12, 242e12
    x = np.logspace(-0.3, 4.1, 300)
    fig, ax = plt.subplots(figsize=(11, 6.0))
    ax.plot(x, np.minimum(peak16, bw * x) / 1e12, color=BLUE, lw=3.4, label="bf16 roof 121 TFLOPS")
    ax.plot(x, np.minimum(peak8, bw * x) / 1e12, color=RED, lw=3.4, ls="--", label="FP8 roof 242 TFLOPS")
    for tokens, label, (tx, ty) in [
        (1, "decode, batch 1", (2.2, 0.2)),
        (16, "decode, batch 16", (25, 1.6)),
        (256, "prefill chunk of\n256 tokens", (18, 150)),
        (2004, "prefill of a\n2,004-token prompt", (600, 40)),
    ]:
        y = min(peak16, bw * tokens) / 1e12
        ax.plot(tokens, y, "o", color=INK, ms=11)
        ax.text(tx, ty, label, fontsize=17)
    ax.axvline(403, color=BLUE, ls=":", lw=1.8)
    ax.axvline(807, color=RED, ls=":", lw=1.8)
    ax.text(380, 0.2, "ridge 403", rotation=90, color=BLUE, fontsize=15, va="bottom", ha="right")
    ax.text(760, 0.2, "ridge 807", rotation=90, color=RED, fontsize=15, va="bottom", ha="right")
    ax.text(0.6, 14, "memory-bound:\n300 GB/s sets the speed", color=GREY, fontsize=18)
    ax.text(1200, 3.5, "compute-bound:\ntensor cores set\nthe speed", color=GREY, fontsize=18)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.5, 1.3e4)
    ax.set_ylim(0.15, 600)
    ax.set_xlabel("tokens processed per pass over the weights (FLOP per byte, bf16)")
    ax.set_ylabel("attainable TFLOPS")
    ax.legend(loc="upper left", frameon=False, fontsize=16)
    save(fig, "roofline")


def fig_paper_vs_measured():
    """Slide 12: from the datasheet number to the measured one, standard-tier users on one L4, FP8 (note 12 sec 3)."""
    steps = [
        ("datasheet,\nLittle's law", 5301, GREY),
        ("prefill at\n17 % of peak", 3918, GREY),
        ("prefill alone\nfills the GPU", 897, GREY),
        ("queue and\nlong prompts", 159, GREY),
        ("measured\n(3 seeds)", 225, RED),
    ]
    fig, ax = plt.subplots(figsize=(11, 5.9))
    bars = ax.bar(range(len(steps)), [s[1] for s in steps], color=[s[2] for s in steps], width=0.62)
    for b, s in zip(bars, steps):
        label = f"{s[1]:,}" if s[2] == GREY else "~225\nborderline"
        ax.text(
            b.get_x() + b.get_width() / 2,
            s[1] * 1.12,
            label,
            ha="center",
            va="bottom",
            fontsize=18,
            fontweight="bold",
        )
    ax.set_yscale("log")
    ax.set_ylim(60, 15000)
    ax.set_xticks(range(len(steps)), [s[0] for s in steps], fontsize=16)
    ax.set_ylabel("users at the standard tier (log)")
    save(fig, "paper-vs-measured")


# ------------------------------------------------------------------ single GPU (slides 13 to 17)
def fig_techniques():
    """Slide 13: standard-tier share at U=450 for each variant (docs/report/figures/data/ch05-u450-variants.csv)."""
    data = rows(DATA / "ch05-u450-variants.csv")
    pick = [
        ("SGLang default chunk", "default\nchunk", GREY),
        ("SGLang chunk 256", "chunked\nprefill 256", RED),
        ("SGLang chunk 512", "chunk\n512", GREY),
        ("SGLang chunk 1024", "chunk\n1024", GREY),
        ("+ torch.compile (chunk 256)", "+ torch.\ncompile", GREY),
        ("+ schedule lpm (chunk 256)", "+ schedule\nlpm", GREY),
    ]
    fig, ax = plt.subplots(figsize=(11, 5.7))
    vals = [float(next(r for r in data if r["label"] == k)["standard"]) for k, _, _ in pick]
    bars = ax.bar(range(len(pick)), vals, color=[c for _, _, c in pick], width=0.62)
    bar_labels(ax, bars, "{:.2f}", dy=0.01, fs=18)
    ax.axhline(0.90, color=INK, ls="--", lw=1.6)
    ax.text(5.45, 0.905, "pass line 0.90", ha="right", fontsize=16)
    ax.set_xticks(range(len(pick)), [l for _, l, _ in pick], fontsize=16)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("standard-tier share at U = 450")
    save(fig, "techniques")


def fig_precision():
    """Slide 14: standard-tier share at C = 4, 8, 16 for bf16, FP8, INT4 (note 07 sec 1, one seed)."""
    cs = ["C = 4", "C = 8", "C = 16"]
    series = [
        ("bf16", [0.82, 0.62, 0.23], GREY),
        ("FP8", [0.94, 0.92, 0.58], RED),
        ("INT4 + FP8 KV", [0.94, 0.92, 0.55], BLUE),
    ]
    fig, ax = plt.subplots(figsize=(11, 5.7))
    w = 0.26
    for j, (label, vals, color) in enumerate(series):
        bars = ax.bar([i + (j - 1) * w for i in range(3)], vals, w, color=color, label=label)
        bar_labels(ax, bars, "{:.2f}", dy=0.01, fs=16)
    ax.set_xticks(range(3), cs)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("standard-tier share (think time 0)")
    ax.legend(frameon=False, loc="upper right")
    save(fig, "precision")


def fig_prefix():
    """Slide 15: prefix (radix) cache, U = 498, 10 min, one seed (note 07 sec 4)."""
    labels = [
        "radix cache off\n(no prefix hit)",
        "radix cache on\n(prefix hit 14.9 %)",
        "HiCache + 8 GB host\n(prefix hit 14.6 %)",
    ]
    std = [0.69, 0.78, 0.78]
    hit = [None, 14.9, 14.6]
    fig, ax = plt.subplots(figsize=(10, 5.4))
    bars = ax.bar(range(3), std, color=[GREY, RED, BLUE], width=0.58)
    bar_labels(ax, bars, "{:.2f}", dy=0.01, fs=19)
    ax.set_xticks(range(3), labels, fontsize=16)
    ax.set_ylim(0.5, 0.9)
    ax.set_ylabel("standard-tier share at U = 498")
    save(fig, "prefix")


def fig_attainment():
    """Slide 17: attainment against users on one L4 (results-slo-table.md: 8a, 4e, 24a, 12a; error bars = sd of 3 seeds)."""
    one = {  # U: (strict, standard, relaxed); 8a at 150 225 600 750 900, 4e at 300 450
        150: (0.752, 0.898, 0.952),
        300: (0.587, 0.860, 0.931),
        450: (0.459, 0.842, 0.982),
        600: (0.198, 0.521, 0.872),
        750: (0.045, 0.140, 0.327),
        900: (0.001, 0.009, 0.042),
    }
    three = {  # U: ((mean, sd) strict, standard, relaxed): 24a at 225, 12a at 260 and 560
        225: ((0.647, 0.008), (0.906, 0.017), (0.986, 0.012)),
        260: ((0.599, 0.009), (0.886, 0.021), (0.973, 0.020)),
        560: ((0.186, 0.056), (0.506, 0.149), (0.804, 0.125)),
    }
    fig, ax = plt.subplots(figsize=(11, 5.9))
    for k, (name, color) in enumerate(
        [("strict  0.5 s", RED), ("standard  1 s", BLUE), ("relaxed  2 s", SAGE)]
    ):
        pts = dict((u, v[k]) for u, v in one.items())
        pts.update({u: v[k][0] for u, v in three.items()})
        us = sorted(pts)
        ax.plot(us, [pts[u] for u in us], color=color, lw=2.6, alpha=0.9, label=name)
        ax.errorbar(
            list(three),
            [v[k][0] for v in three.values()],
            yerr=[v[k][1] for v in three.values()],
            fmt="o",
            color=color,
            ms=9,
            capsize=5,
            lw=2.4,
        )
    ax.axhline(0.90, color=INK, ls="--", lw=1.6)
    ax.text(905, 0.915, "pass line 0.90", ha="right", fontsize=16)
    ax.set_xlabel("users U (real think time)")
    ax.set_ylabel("share of requests inside the tier")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, loc="lower left")
    save(fig, "attainment")


# ------------------------------------------------------------------ multi-GPU (slides 18 to 20)
def fig_capacity():
    """Slide 18: users at the standard edge per layout (docs/results/final-capacity-summary.md)."""
    labels = ["1 x L4", "2 x L4\nlength-aware", "4 x L4\n2 long + 2 short"]
    holds = [225, 640, 1200]
    fails = [260, 800, 1500]
    fig, ax = plt.subplots(figsize=(11, 5.9))
    bars = ax.bar(range(3), holds, color=[LIGHT["blue"], BLUE, BLUE], edgecolor=BLUE, width=0.55)
    bars[0].set_hatch("//")
    for i, (b, h, f) in enumerate(zip(bars, holds, fails)):
        ax.plot(i, f, "v", color=RED, ms=14)
        ax.text(i + 0.1, f, f"fails at {f:,}", color=RED, fontsize=17, va="center")
        if i == 0:
            ax.text(i, f + 110, "225\n(borderline)", ha="center", fontsize=21, fontweight="bold", va="bottom")
        else:
            ax.text(i, h - 40, f"{h:,}", ha="center", fontsize=24, fontweight="bold", va="top", color="white")
    ax.set_xticks(range(3), labels)
    ax.set_ylim(0, 1750)
    ax.set_ylabel("users at the standard tier")
    save(fig, "capacity")


def fig_layouts():
    """Slide 19: standard share at U = 400 and 520 on 2 x L4, five layouts (docs/notes/16-two-gpu-design.md sec 'Reading')."""
    layouts = [
        ("round robin\n2 replicas", 0.895, 0.921, GREY),
        ("tensor\nparallel 2", 0.880, 0.872, GREY),
        ("length-aware\n2 replicas", 0.916, 0.951, BLUE),
        ("prefill/decode\nsplit", 0.569, 0.243, RED),
        ("split, prefill\nchunk 2048", 0.736, 0.617, RED),
    ]
    fig, ax = plt.subplots(figsize=(11.5, 5.9))
    w = 0.36
    b1 = ax.bar(
        [i - w / 2 for i in range(5)],
        [l[1] for l in layouts],
        w,
        color=[l[3] for l in layouts],
        alpha=0.55,
        label="U = 400",
    )
    b2 = ax.bar(
        [i + w / 2 for i in range(5)],
        [l[2] for l in layouts],
        w,
        color=[l[3] for l in layouts],
        label="U = 520",
    )
    bar_labels(ax, b1, "{:.2f}", dy=0.01, fs=15)
    bar_labels(ax, b2, "{:.2f}", dy=0.01, fs=15)
    ax.axhline(0.90, color=INK, ls="--", lw=1.5)
    ax.set_xticks(range(5), [l[0] for l in layouts], fontsize=16)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("standard-tier share (1 seed)")
    ax.legend(frameon=False, loc="upper right", fontsize=16)
    save(fig, "layouts")


def fig_moe_lora():
    """Slide 20: MoE on 2 x L4 (note 23, 1 seed) and multi-LoRA at U = 225 (note 08 sec 7, session 13, 1 seed)."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 6.0), gridspec_kw={"width_ratios": [0.8, 1.2]})
    bars = a.bar([0, 1], [0.931, 0.669], color=[BLUE, RED], width=0.55)
    bar_labels(a, bars, "{:.3f}", dy=0.01, fs=18)
    a.set_xticks([0, 1], ["4B x 2 replicas\nU = 640 (3 seeds)", "30B-A3B MoE\nU = 160 (1 seed)"], fontsize=15)
    a.axhline(0.90, color=INK, ls="--", lw=1.5)
    a.set_ylim(0, 1.08)
    a.set_ylabel("standard-tier share")
    a.set_title("2 x L4: replicas against MoE")
    labels = ["no LoRA", "r16 x 16\nZipf", "r64 x 16\nZipf", "r16 x 64\nuniform"]
    vals = [0.956, 0.925, 0.882, 0.876]
    bars = b.bar(range(4), vals, color=[GREY, BLUE, RED, RED], width=0.58)
    bar_labels(b, bars, "{:.3f}", dy=0.004, fs=18)
    b.axhline(0.90, color=INK, ls="--", lw=1.5)
    b.set_xticks(range(4), labels, fontsize=15)
    b.set_ylim(0.7, 1.0)
    b.set_title("1 x L4, U = 225: multi-LoRA")
    fig.tight_layout()
    save(fig, "moe-lora")


# ------------------------------------------------------------------ KV offload (slides 21 and 22)
def fig_hicache():
    """Slide 22: HiCache 64 GB against radix only, one L4, 1 seed, no error bars (CHANGELOG Step 158)."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 5.4))
    us = ["U = 260", "U = 520"]
    w = 0.36
    hit_r, hit_h = [23.1, 16.0], [34.6, 29.2]
    std_r, std_h = [0.914, 0.582], [0.927, 0.770]
    for ax, (r, h), fmt, ylab, ylim in [
        (a, (hit_r, hit_h), "{:.1f}", "prefix hit (% of prompt tokens)", 42),
        (b, (std_r, std_h), "{:.3f}", "standard-tier share", 1.08),
    ]:
        b1 = ax.bar([i - w / 2 for i in range(2)], r, w, color=GREY, label="radix cache only")
        b2 = ax.bar([i + w / 2 for i in range(2)], h, w, color=RED, label="HiCache, 64 GB host")
        bar_labels(ax, b1, fmt, dy=ylim * 0.012, fs=18)
        bar_labels(ax, b2, fmt, dy=ylim * 0.012, fs=18)
        ax.set_xticks(range(2), us)
        ax.set_ylim(0, ylim)
        ax.set_ylabel(ylab)
    b.axhline(0.90, color=INK, ls="--", lw=1.5)
    handles, labels = a.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=16, bbox_to_anchor=(0.5, -0.08)
    )
    fig.text(0.5, -0.14, "1 seed, no error bars", ha="center", fontsize=17, color=RED)
    fig.tight_layout()
    save(fig, "hicache")


# ------------------------------------------------------------------ endpoint (slides 23 to 29)
def _box(ax, x, y, w, h, text, fc, ec, fs=16, bold=False):
    ax.add_patch(
        FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=1.8)
    )
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        fontweight="bold" if bold else "normal",
        linespacing=1.3,
    )


def _arrow(ax, p, q, text=None, dy=0.0, color=INK, style="-|>", fs=14):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=20, lw=2.0, color=color))
    if text:
        ax.text(
            (p[0] + q[0]) / 2,
            (p[1] + q[1]) / 2 + dy,
            text,
            ha="center",
            va="bottom",
            fontsize=fs,
            color=color,
        )


def fig_architecture():
    """Slide 26: the serverless endpoint (docs/notes/33, docs/serve/structure.md, CHANGELOG steps 135-142, 144)."""
    fig = plt.figure(figsize=(14, 5.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 39)
    ax.axis("off")
    ax.add_patch(
        FancyBboxPatch(
            (17, 0.8),
            55,
            37,
            boxstyle="round,pad=0.2,rounding_size=1.5",
            fc="#FBF9F5",
            ec=GREY,
            lw=1.4,
            ls="--",
        )
    )
    ax.text(18.5, 34.6, "AWS: Lambda, DynamoDB, SQS, S3", fontsize=16, color=GREY)
    _box(ax, 1.5, 21.5, 11, 9, "Users", LIGHT["cream"], GOLD, fs=17, bold=True)
    _box(
        ax,
        21,
        20,
        18,
        12,
        "Gateway Lambda\nauth, fair share,\nslot, relay stream",
        LIGHT["blue"],
        BLUE,
        fs=16,
        bold=True,
    )
    _box(ax, 21, 3, 18, 9, "DynamoDB\nslots, usage, state", LIGHT["sage"], SAGE, fs=16)
    _box(ax, 45, 12.5, 24, 10, "Batch API, worker, sweeper\nSQS and S3", LIGHT["blue"], BLUE, fs=16)
    _box(ax, 45, 1.8, 15, 7.5, "Scaler Lambda", LIGHT["blue"], BLUE, fs=16, bold=True)
    _box(
        ax,
        77,
        12,
        21,
        24,
        "Modal pool\nSGLang on one L4\nper replica\n0 to 4 replicas\nGPU snapshot:\nrestore 14-26 s",
        LIGHT["red"],
        RED,
        fs=16,
        bold=True,
    )
    _arrow(ax, (14, 26), (20, 26))
    ax.text(17, 27.3, "HTTPS", ha="center", fontsize=15)
    _arrow(ax, (40, 29), (76.5, 29))
    ax.text(58, 30.3, "stream tokens", ha="center", fontsize=15)
    _arrow(ax, (30, 19.5), (30, 12.5))
    _arrow(ax, (44.5, 5.5), (39.5, 6.5))
    _arrow(ax, (47, 22.5), (39.5, 22.5), color=GREY)
    ax.text(43.3, 24, "calls", ha="center", fontsize=14, color=GREY)
    _arrow(ax, (60.5, 5.5), (76.5, 13.5), color=RED)
    ax.text(65, 5.2, "set replicas", ha="left", fontsize=15, color=RED)
    save(fig, "architecture")


def fig_ttft_budget():
    """Slide 24: where the time goes: first token through the gateway (CHANGELOG Step 152, note 32, note 38)."""
    labels = [
        "standard limit",
        "engine alone\n(median)",
        "through gateway\n(median)",
        "through gateway\n(p95)",
    ]
    lo = [
        1.0,
        0.13,
        0.45,
        1.26,
    ]  # Step 152: p50 0.45-0.47 s, p95 1.26-1.35 s over U = 4..32; engine-only 0.13 s (note 32)
    hi = [1.0, 0.13, 0.47, 1.35]
    colors = [INK, GREY, BLUE, BLUE]
    fig, ax = plt.subplots(figsize=(11, 5.6))
    ax.barh(range(4), hi, color=colors, height=0.55)
    ax.barh(range(4), lo, color=colors, height=0.55)
    for i, (a, b) in enumerate(zip(lo, hi)):
        ax.text(
            b + 0.02,
            i,
            f"{a:.2f} s" if a == b else f"{a:.2f} to {b:.2f} s",
            va="center",
            fontsize=19,
            fontweight="bold",
        )
    ax.axvline(1.0, color=RED, ls="--", lw=2)
    ax.set_yticks(range(4), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.7)
    ax.set_xlabel("time to first token (s)")
    ax.grid(axis="y", visible=False)
    save(fig, "ttft-budget")


def fig_autoscale():
    """Slide 25: cost per day, autoscaling against a fixed 4 x L4 (docs/report/chapters/08-serving-system.tex tab:ch08-sim, simulation at USD 0.80 per L4-hour)."""
    profiles = ["weekday", "weekend", "spike\n(100 to 1200 in 5 min)"]
    auto = [42, 19, 21]
    static = [77, 77, 77]
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    w = 0.34
    b1 = ax.bar([i - w / 2 for i in range(3)], auto, w, color=RED, label="autoscale 1 / 2 / 4")
    b2 = ax.bar([i + w / 2 for i in range(3)], static, w, color=GREY, label="static 4 x L4")
    bar_labels(ax, b1, "${:.0f}", dy=1.5, fs=19)
    bar_labels(ax, b2, "${:.0f}", dy=1.5, fs=19)
    ax.set_xticks(range(3), profiles)
    ax.set_ylim(0, 92)
    ax.set_ylabel("simulated cost per day (USD)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=16)
    save(fig, "autoscale")


def fig_snapshot():
    """Slide 26: cold start of the Modal pool, seconds to a healthy chat (CHANGELOG steps 143 and 144)."""
    labels = ["no snapshot\n(batch 0)", "first start\n(creates snapshot)", "restore 1", "restore 2"]
    vals = [235, 291, 26, 14]
    fig, ax = plt.subplots(figsize=(11, 5.6))
    bars = ax.bar(range(4), vals, color=[GREY, GREY, RED, RED], width=0.58)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 6, f"{v} s", ha="center", fontsize=22, fontweight="bold")
    ax.set_xticks(range(4), labels, fontsize=16)
    ax.set_ylim(0, 340)
    ax.set_ylabel("seconds until a healthy chat")
    save(fig, "snapshot")


def fig_gateway_slo():
    """Slide 30: SLO through the gateway on one real L4, bf16, Triton backend, 8 slots (CHANGELOG Step 152)."""
    us = [4, 8, 16, 32]
    std = [0.73, 0.83, 0.83, 0.87]
    rel = [1.00, 1.00, 0.96, 1.00]
    fig, ax = plt.subplots(figsize=(11, 5.8))
    ax.plot(us, std, color=BLUE, lw=3.4, marker="o", ms=11, label="standard (1 s)")
    ax.plot(us, rel, color=SAGE, lw=3.4, marker="s", ms=11, label="relaxed (2 s)")
    for u, s, r in zip(us, std, rel):
        ax.text(u, s - 0.055, f"{s:.2f}", ha="center", fontsize=17, color=BLUE)
        ax.text(u, r + 0.015, f"{r:.2f}", ha="center", fontsize=17, color=SAGE)
    ax.axhline(0.90, color=INK, ls="--", lw=1.6)
    ax.text(32.5, 0.905, "pass line 0.90", ha="right", va="bottom", fontsize=16)
    ax.set_xticks(us)
    ax.set_xlim(2, 34)
    ax.set_ylim(0.6, 1.1)
    ax.set_xlabel("simulated users U (think time 20 s)")
    ax.set_ylabel("share of requests inside the tier")
    ax.legend(frameon=False, loc="lower right")
    save(fig, "gateway-slo")


def fig_cost():
    """Slide 32: dollars per hour for 1,000 users at the standard edge = 1000 / (users per dollar-hour)
    (users per dollar-hour from docs/results/final-capacity-summary.md: 281, 400, 375 = edge / (GPUs x 0.80); $0.80 per L4-hour, GPU only)."""
    labels = ["1 x L4", "2 x L4", "4 x L4"]
    per_dollar = [281, 400, 375]
    cost = [1000 / u for u in per_dollar]
    fig, ax = plt.subplots(figsize=(11, 5.6))
    bars = ax.bar(range(3), cost, color=[BLUE, RED, BLUE], width=0.55)
    for b, c in zip(bars, cost):
        ax.text(
            b.get_x() + b.get_width() / 2, c + 0.08, f"${c:.1f}", ha="center", fontsize=24, fontweight="bold"
        )
    ax.set_xticks(range(3), labels)
    ax.set_ylim(0, 6)
    ax.set_ylabel("USD per hour for 1,000 users")
    save(fig, "cost")



def fig_box():
    """Slide 'Two L40S on one box': 2-GPU capacity and the measured all-reduce (CHANGELOG steps 227 and 228)."""
    # standard-tier edge, 1 seed each: runs 0908 (40b), 1228 (40f), 1025 (40c); 1 GPU = 40a / 10a (U 1434 holds, 0.934)
    labels = ["1 x L40S\nSGLang", "2 x L40S TP 2\nSGLang", "2 replicas\nSGLang", "2 replicas\nvLLM", "2 replicas\nTRT-LLM"]
    holds = [1434, 1702, 3223, 3548, 0]
    colors = [LIGHT["blue"], GREY, BLUE, SAGE, RED]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(16, 6.2), gridspec_kw={"width_ratios": [1.45, 1]})
    bars = ax.bar(range(5), holds, color=colors, edgecolor=INK, linewidth=0.6, width=0.62)
    bars[0].set_hatch("//")
    for i, h in enumerate(holds):
        if h:
            ax.text(i, h + 60, f"{h:,}", ha="center", va="bottom", fontsize=21, fontweight="bold")
        else:  # 40h: U 3000 / 1500 / 750 = 0.892 / 0.865 / 0.832, run stopped (CHANGELOG step 228)
            ax.text(i, 120, "none\n(fails\n750-3,000)", ha="center", va="bottom", fontsize=16, color=RED)
    ax.set_xticks(range(5), labels, fontsize=15)
    ax.set_ylim(0, 4100)
    ax.set_ylabel("users at the standard tier")
    ax.set_title("2 x L40S, PCIe only (no P2P), 1 seed")
    # 40i allreduce.csv, CUDA-graph mode: 72 all-reduces of [b, 2560] bf16 per decode step
    b = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    ms = [1.28, 1.37, 1.52, 1.72, 2.10, 3.11, 4.21, 6.15, 9.04]
    ax2.plot(b, ms, "o-", color=RED, lw=2.5, ms=8, label="all-reduce per decode step")
    ax2.axhspan(9.9, 12.1, color=LIGHT["blue"], label="TP 2 TPOT p50 (U 1,434-1,702)")
    ax2.axvspan(5, 10, color=LIGHT["cream"], label="running batch p50-p90")
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(b, [str(x) for x in b])
    ax2.set_xlabel("decode batch")
    ax2.set_ylabel("ms")
    ax2.set_ylim(0, 13)
    ax2.set_title("NCCL via host memory, 14.7 GB/s")
    ax2.legend(loc="center left", fontsize=14)
    fig.tight_layout()
    save(fig, "box")

# ------------------------------------------------------------------ picture-first slides (one figure + one line)
TRACE_LABEL = {"azure-conv": "Azure\nconversation", "azure-code": "Azure\ncode", "burstgpt": "BurstGPT"}
TRACE_ORDER = ["azure-conv", "azure-code", "burstgpt"]


def fig_4v():
    """Slide '49.1 M requests and the 4V': volume, variety, velocity per trace
    (results/traces/lengths.csv: requests, prompt p50 / p99 / max; results/traces/arrivals.csv: peak-hour factor, CV)."""
    ln = {r["source"]: r for r in rows(TRACES / "lengths.csv") if r["measure"] == "in_tok"}
    ar = {r["source"]: r for r in rows(TRACES / "arrivals.csv")}
    colors = [SRC_COLOR[s] for s in TRACE_ORDER]
    labels = [TRACE_LABEL[s] for s in TRACE_ORDER]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(17, 6.0))
    req = [int(ln[s]["requests"]) / 1e6 for s in TRACE_ORDER]
    bars = a.bar(range(3), req, color=colors, width=0.6)
    for bb, v in zip(bars, req):
        a.text(bb.get_x() + bb.get_width() / 2, v + 0.5, f"{v:.1f} M", ha="center", fontsize=19, fontweight="bold")
    a.set_xticks(range(3), labels, fontsize=16)
    a.set_ylim(0, 32)
    a.set_ylabel("requests (millions)")
    a.set_title(f"Volume: {sum(req):.1f} M requests")
    # Variety: p50 bar, p99 tick, max dot (log axis)
    p50 = [float(ln[s]["p50"]) for s in TRACE_ORDER]
    p99 = [float(ln[s]["p99"]) for s in TRACE_ORDER]
    mx = [float(ln[s]["max"]) for s in TRACE_ORDER]
    bars = b.bar(range(3), p50, color=colors, width=0.6, label="median")
    for i, (m, p, x) in enumerate(zip(p50, p99, mx)):
        b.text(i, m * 0.55, f"{m:,.0f}", ha="center", fontsize=17, color="white", fontweight="bold")
        b.plot([i - 0.3, i + 0.3], [p, p], color=INK, lw=3)
        b.text(i, p * 1.25, f"p99 {p / 1000:.1f}k", ha="center", va="bottom", fontsize=15)
        if x > 20000:
            b.plot(i, x, "o", color=RED, ms=11)
            b.text(i - 0.12, x, f"max {x / 1000:.0f}k", va="center", ha="right", fontsize=15, color=RED)
    b.set_yscale("log")
    b.set_ylim(100, 300000)
    b.set_xticks(range(3), labels, fontsize=16)
    b.set_xlim(-0.6, 2.6)
    b.set_ylabel("prompt tokens (log)")
    b.set_title("Variety: long-tailed prompts")
    peak = [float(ar[s]["peak_hour_factor"]) for s in TRACE_ORDER]
    cv = [float(ar[s]["cv"]) for s in TRACE_ORDER]
    bars = c.bar(range(3), peak, color=colors, width=0.6)
    for bb, v, k in zip(bars, peak, cv):
        c.text(bb.get_x() + bb.get_width() / 2, v + 0.4, f"{v:.1f} x", ha="center", fontsize=19, fontweight="bold")
        c.text(bb.get_x() + bb.get_width() / 2, v + 2.4, f"CV {k:.1f}", ha="center", fontsize=15, color=GREY)
    c.set_xticks(range(3), labels, fontsize=16)
    c.set_ylim(0, 25)
    c.set_ylabel("peak hour / mean")
    c.set_title("Velocity: bursty peaks")
    fig.tight_layout()
    save(fig, "4v")


def fig_bytes():
    """Slide 'Bytes per token': weights, KV bytes per token, decode time per token, prefill time per token, bf16 vs FP8
    (docs/report/figures/data/ch05-fp8-floor.csv, ch07-kv-bytes.csv, ch04-calibration.csv)."""
    fl = {r["config"]: r for r in rows(DATA / "ch05-fp8-floor.csv")}
    kv = [r for r in rows(DATA / "ch07-kv-bytes.csv") if r["model"].startswith("Qwen3-4B")]
    kvb = {"bf16" if r["bytes_per_element"] == "2" else "FP8": int(r["bytes_per_token"]) for r in kv}
    cal = next(
        r for r in rows(DATA / "ch04-calibration.csv") if r["quantity"] == "prefill ms per token" and r["gpu"] == "L4"
    )
    fig, axs = plt.subplots(1, 4, figsize=(18, 5.8), gridspec_kw={"width_ratios": [0.8, 0.8, 1.25, 1.0]})
    cfg = ["bf16", "FP8"]
    col = [GREY, RED]
    a, b, c, d = axs
    w = [float(fl[k]["weights_gb"]) for k in cfg]
    bars = a.bar(range(2), w, color=col, width=0.6)
    bar_labels(a, bars, "{:.0f} GB", dy=0.15, fs=19)
    a.set_xticks(range(2), cfg)
    a.set_ylim(0, 10)
    a.set_title("weights")
    kib = [kvb[k] / 1024 for k in cfg]
    bars = b.bar(range(2), kib, color=col, width=0.6)
    bar_labels(b, bars, "{:.0f} KiB", dy=2, fs=19)
    b.set_xticks(range(2), cfg)
    b.set_ylim(0, 175)
    b.set_title("KV cache per token")
    x = [0, 1]
    paper = [float(fl[k]["paper_tpot_ms"]) for k in cfg]
    meas = [float(fl[k]["measured_tpot_ms"]) for k in cfg]
    ww = 0.36
    b1 = c.bar([i - ww / 2 for i in x], paper, ww, color=LIGHT["blue"], edgecolor=BLUE, hatch="//", label="floor: weights / 300 GB/s")
    b2 = c.bar([i + ww / 2 for i in x], meas, ww, color=BLUE, label="measured, idle")
    bar_labels(c, b1, "{:.1f}", dy=0.5, fs=17)
    bar_labels(c, b2, "{:.1f}", dy=0.5, fs=17)
    c.set_xticks(x, cfg)
    c.set_ylim(0, 48)
    c.set_ylabel("ms")
    c.set_title("decode: time per token")
    c.legend(frameon=False, fontsize=14, loc="upper right")
    pv = [float(cal["datasheet"]), float(cal["measured_sglang_256"])]
    bars = d.bar(range(2), pv, color=[LIGHT["blue"], BLUE], edgecolor=BLUE, width=0.6)
    bars[0].set_hatch("//")
    bar_labels(d, bars, "{:.3f} ms", dy=0.004, fs=18)
    d.set_xticks(range(2), ["datasheet", "measured"])
    d.set_ylim(0, 0.24)
    d.set_title("prefill per token, FP8")
    for ax in axs:
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "bytes")


def fig_tech_scorecard():
    """Slide 'The techniques we tried on one L4': standard-tier share before -> after, one seed each.
    FP8 at C = 8: note 07 sec 1 (as fig_precision); prefix cache at U = 498: note 07 sec 4 (as fig_prefix);
    chunk 256, torch.compile, lpm at U = 450: docs/report/figures/data/ch05-u450-variants.csv (as fig_techniques)."""
    u450 = {r["label"]: float(r["standard"]) for r in rows(DATA / "ch05-u450-variants.csv")}
    items = [  # (label, before, after, kept?)
        ("FP8 weights + FP8 KV\n(C = 8, against bf16)", 0.62, 0.92, True),
        ("prefix (radix) cache\n(U = 498, against off)", 0.69, 0.78, True),
        ("chunked prefill 256\n(U = 450, against default)", u450["SGLang default chunk"], u450["SGLang chunk 256"], True),
        ("torch.compile\n(U = 450, against chunk 256)", u450["SGLang chunk 256"], u450["+ torch.compile (chunk 256)"], False),
        ("lpm schedule\n(U = 450, against chunk 256)", u450["SGLang chunk 256"], u450["+ schedule lpm (chunk 256)"], False),
    ]
    fig, ax = plt.subplots(figsize=(16, 6.6))
    for i, (lab, b0, b1, keep) in enumerate(items):
        color = SAGE if b1 > b0 else RED
        ax.annotate("", xy=(b1, i), xytext=(b0, i), arrowprops=dict(arrowstyle="-|>", lw=3.5, color=color, mutation_scale=28))
        ax.plot(b0, i, "o", color=GREY, ms=14)
        ax.text(b0, i - 0.22, f"{b0:.2f}", ha="center", fontsize=18, color=GREY)
        ax.text(b1, i + 0.42, f"{b1:.2f}", ha="center", fontsize=20, color=color, fontweight="bold")
        ax.text(1.005, i, "kept" if keep else "dropped", va="center", fontsize=18, color=SAGE if keep else RED)
    n = len(items)
    ax.axvline(0.90, color=INK, ls="--", lw=1.6)
    ax.text(0.903, -0.6, "pass line 0.90", fontsize=15)
    ax.set_yticks(range(n), [l for l, *_ in items], fontsize=16)
    ax.set_ylim(n - 0.3, -0.8)
    fig.text(0.5, -0.04, "Speculative decoding: EAGLE3 worst under load, dropped; NGRAM works, first request 122 s",
             fontsize=17, color=RED, ha="center")
    ax.set_xlim(0.5, 1.07)
    ax.set_xlabel("standard-tier share, before -> after (1 seed)")
    ax.grid(axis="y", visible=False)
    save(fig, "tech-scorecard")


def fig_engines_l4():
    """Slide 'SGLang, vLLM and TensorRT-LLM on one L4': standard share at the edge, FP8.
    SGLang 225 / 260 (3 seeds) and TensorRT-LLM budget 2,048 runs 34a and 34c: docs/report/figures/data/ch05-trtllm-l4.csv;
    vLLM 300 (1 seed), 320 (3 seeds) and TensorRT-LLM budget 256 at 260 / 320: docs/results/results-slo-table.md
    (as on the slide; notes/22-trtllm.md, notes/15)."""
    t = rows(DATA / "ch05-trtllm-l4.csv")
    sg = [(int(r["U"]), float(r["standard"]), float(r["standard_sd"])) for r in t if r["run"] in ("24a", "12a")]
    trt = [(int(r["U"]), float(r["standard"])) for r in t if r["run"] in ("34a", "34c")]
    fig, ax = plt.subplots(figsize=(12, 6.0))
    ax.errorbar([u for u, *_ in sg], [s for _, s, _ in sg], yerr=[d for *_, d in sg], fmt="o-", color=BLUE,
                lw=3, ms=12, capsize=6, label="SGLang (3 seeds)")
    ax.errorbar([300, 320], [0.912, 0.861], yerr=[0, 0.045], fmt="s-", color=SAGE, lw=3, ms=12, capsize=6,
                label="vLLM, Triton backend (300: 1 seed, 320: 3 seeds)")
    ax.plot([260, 320], [0.667, 0.672], "^--", color=GOLD, lw=2.5, ms=13, label="TensorRT-LLM, budget 256 (1 seed)")
    ax.plot([u for u, _ in trt], [s for _, s in trt], "v", color=RED, ms=13, label="TensorRT-LLM, budget 2,048 (1 seed, 2 runs)")
    for u, s, _ in sg:
        ax.text(u, s - 0.045, f"{s:.3f}", ha="center", fontsize=17, color=BLUE)
    for u, s in [(300, 0.912), (320, 0.861)]:
        ax.text(u + 4, s, f"{s:.3f}", ha="left", va="center", fontsize=17, color=SAGE)
    for u, s in [(260, 0.667), (320, 0.672)]:
        ax.text(u, s - 0.04, f"{s:.3f}", ha="center", fontsize=17, color=GOLD)
    ax.text(150, 0.74, "0.767 to 0.789", ha="left", fontsize=17, color=RED)
    ax.axhline(0.90, color=INK, ls="--", lw=1.6)
    ax.text(140, 0.905, "pass line 0.90", ha="left", va="bottom", fontsize=15)
    ax.set_xlim(135, 350)
    ax.set_ylim(0.45, 0.97)
    ax.set_xlabel("users U on one L4 (FP8 weights + KV)")
    ax.set_ylabel("standard-tier share")
    ax.legend(frameon=False, loc="lower left", fontsize=15)
    save(fig, "engines-l4")


def fig_offload8():
    """Slide 'Offload with an 8 GB host pool': pool sizes and result, U = 498, 1 seed.
    GPU pool 154,343 tokens: docs/notes/20-kv-reuse-offload.md sec 2; host 8 GB = 108,506 tokens:
    docs/report/figures/data/ch07-pools.csv; share 0.78 / 0.78 and hit 14.9 / 14.6 %: note 07 sec 4 (as fig_prefix)."""
    host8 = next(int(r["tokens"]) for r in rows(DATA / "ch07-pools.csv") if r["pool"].startswith("host 8 GB"))
    fig, (a, b) = plt.subplots(1, 2, figsize=(15, 5.8), gridspec_kw={"width_ratios": [1, 1.15]})
    toks = [154343, host8]
    vals = [t / 1000 for t in toks]
    bars = a.barh([0, 1], vals, color=[BLUE, GREY], height=0.55)
    for bb, v, t in zip(bars, vals, toks):
        a.text(v + 3, bb.get_y() + bb.get_height() / 2, f"{t:,}", va="center", fontsize=20, fontweight="bold")
    a.set_yticks([0, 1], ["GPU pool\n(one L4)", "host pool\n8 GB"])
    a.invert_yaxis()
    a.set_xlim(0, 230)
    a.set_xlabel("KV tokens the pool holds (thousands)")
    a.set_title("the host pool is smaller than the GPU pool")
    a.grid(axis="y", visible=False)
    lab = ["radix only", "HiCache, 8 GB host"]
    hit = [14.9, 14.6]
    std = [0.78, 0.78]
    bars = b.bar([0, 1], std, color=[GREY, RED], width=0.55)
    for bb, s, h in zip(bars, std, hit):
        x = bb.get_x() + bb.get_width() / 2
        b.text(x, s + 0.01, f"{s:.2f}", ha="center", fontsize=24, fontweight="bold")
        b.text(x, 0.55, f"prefix hit\n{h:.1f} %", ha="center", fontsize=18, color="white", fontweight="bold")
    b.axhline(0.90, color=INK, ls="--", lw=1.5)
    b.set_xticks([0, 1], lab)
    b.set_ylim(0.5, 0.95)
    b.set_ylabel("standard-tier share, U = 498")
    b.set_title("same share, no extra hits (1 seed)")
    fig.tight_layout()
    save(fig, "offload8")


def fig_vllm_offload():
    """Slide 'vLLM host offload': one L4, FP8 KV, 64 GiB host pool, 1 seed (CHANGELOG steps 169 and 170)."""
    us = ["U = 320", "U = 520"]
    hit = ([0.233, 0.162], [0.348, 0.289])
    std = ([0.904, 0.783], [0.915, 0.799])
    fig, (a, b) = plt.subplots(1, 2, figsize=(15, 5.8))
    w = 0.36
    for ax, (r, o), ylab, ylim in [(a, hit, "prefix hit", 0.45), (b, std, "standard-tier share", 1.08)]:
        b1 = ax.bar([i - w / 2 for i in range(2)], r, w, color=GREY, label="baseline")
        b2 = ax.bar([i + w / 2 for i in range(2)], o, w, color=RED, label="host offload, 64 GiB")
        bar_labels(ax, b1, "{:.3f}", dy=ylim * 0.012, fs=18)
        bar_labels(ax, b2, "{:.3f}", dy=ylim * 0.012, fs=18)
        ax.set_xticks(range(2), us)
        ax.set_ylim(0, ylim)
        ax.set_ylabel(ylab)
        ax.grid(axis="x", visible=False)
    a.set_title("hit: +11.5 and +12.7 points")
    b.set_title("SLO: inside noise (0.02 to 0.05)")
    b.axhline(0.90, color=INK, ls="--", lw=1.5)
    handles, labels = a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=17, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout()
    save(fig, "vllm-offload")


def fig_sim_vs_box():
    """Slide 'Simulation, and what the L40S box measured'.
    Left: simulated prefill-busy change against host pool size on one L4 (docs/report/figures/data/ch07-sim-offload.csv).
    Right: four routers on 2 SGLang replicas, 2 x L40S, U = 3,223, 1 seed (CHANGELOG step 241, run 9000)."""
    sim = rows(DATA / "ch07-sim-offload.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(16, 6.0), gridspec_kw={"width_ratios": [1, 1.2]})
    for u, color, mk in [("260", BLUE, "o"), ("520", RED, "s")]:
        pts = [(int(r["host_gb"]), float(r["busy_change_pct"])) for r in sim if r["users"] == u]
        a.plot([p[0] for p in pts], [p[1] for p in pts], mk + "-", color=color, lw=3, ms=10, label=f"U = {u}")
        for x, y in pts:
            if x in (64, 128):
                dy = 1.2 if u == "260" else -2.6
                a.text(x, y + dy, f"{y:.0f} %", ha="center", fontsize=16, color=color)
    a.set_xticks([0, 16, 32, 64, 128])
    a.set_ylim(-37, 3)
    a.set_xlabel("host pool (GB)")
    a.set_ylabel("prefill work change (%)")
    a.set_title("simulation, 1 x L4 (no GPU)")
    a.legend(frameon=False, loc="lower left")
    routers = ["cache-aware", "length-aware", "round robin", "sticky"]
    std = [0.948, 0.925, 0.920, 0.910]
    hit = [11.6, 11.5, 6.5, 11.9]
    bars = b.bar(range(4), std, color=[SAGE, BLUE, GREY, RED], width=0.6)
    for bb, s, h in zip(bars, std, hit):
        x = bb.get_x() + bb.get_width() / 2
        b.text(x, s + 0.004, f"{s:.3f}", ha="center", fontsize=20, fontweight="bold")
        b.text(x, 0.83, f"hit\n{h:.1f} %", ha="center", fontsize=17, color="white", fontweight="bold")
    b.axhline(0.90, color=INK, ls="--", lw=1.5)
    b.set_xticks(range(4), routers, fontsize=16)
    b.set_ylim(0.8, 0.97)
    b.set_ylabel("standard-tier share")
    b.set_title("measured: 2 x L40S, U = 3,223, 1 seed")
    b.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "sim-vs-box")


def fig_coldstart_user():
    """Slide 'What the user sees while a replica starts': first chat to a pool at zero, real L4, snapshot on
    (CHANGELOG steps 145 and 148: before the rule 503 at 30 s, 200 about 21 s later; with the rule 200 after 60 s;
    cold-start timeout 90 s)."""
    fig, ax = plt.subplots(figsize=(16, 4.6))
    rows_ = [("before the rule", 1), ("with the rule", 0)]
    for name, y in rows_:
        ax.text(-2, y, name, ha="right", va="center", fontsize=20, fontweight="bold")
    # before: client waits 30 s, gets 503, retries, 200 about 21 s later
    ax.barh(1, 30, left=0, height=0.42, color=LIGHT["red"], edgecolor=RED)
    ax.text(15, 1, "waiting", ha="center", va="center", fontsize=17)
    ax.plot(30, 1, "X", color=RED, ms=20)
    ax.text(30, 1.38, "503 at 30 s", ha="center", fontsize=18, color=RED, fontweight="bold")
    ax.barh(1, 21, left=30, height=0.42, color=LIGHT["blue"], edgecolor=BLUE)
    ax.text(40.5, 1, "retry", ha="center", va="center", fontsize=17)
    ax.plot(51, 1, "o", color=SAGE, ms=16)
    ax.text(51, 1.38, "200 about 21 s later", ha="left", fontsize=18, color=SAGE)
    # with the rule: held by the gateway, 200 after 60 s; timeout 90 s
    ax.barh(0, 60, left=0, height=0.42, color=LIGHT["sage"], edgecolor=SAGE)
    ax.text(30, 0, "gateway holds the request while the replica starts", ha="center", va="center", fontsize=17)
    ax.plot(60, 0, "o", color=SAGE, ms=16)
    ax.text(60, -0.45, "200 after 60 s", ha="center", fontsize=18, color=SAGE, fontweight="bold")
    ax.axvline(90, color=INK, ls="--", lw=1.8)
    ax.text(89, 0.5, "cold-start\ntimeout 90 s", ha="right", va="center", fontsize=16)
    ax.set_xlim(-1, 100)
    ax.set_ylim(-0.8, 1.85)
    ax.set_yticks([])
    ax.set_xlabel("seconds after the first chat to a pool at zero (real L4, snapshot on)")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    save(fig, "coldstart-user")


CHECKS = [  # case, what, result on real L4s (CHANGELOG steps 146, 150 and 151)
    ("A", "cold start", "first chat 200\nafter 60 s"),
    ("B", "overload", "capacity 8 to 16\n100 % 200"),
    ("C", "burst", "capacity peak 32\n71 % 200 while scaling"),
    ("D", "idle", "back to capacity 0\nno break"),
    ("E", "warm schedule", "capacity 8 before the peak\nchat 200 in 1.7 s"),
    ("F", "kill a container", "chats keep flowing\n100 % 200"),
    ("G", "gateway restart", "capacity 24\nbefore and after"),
    ("H", "batch of 200", "200 of 200 in 28 s\nafter a bug fix"),
    ("I", "scaler dies", "replicas stay\nchats 100 % 200"),
]


def fig_checks():
    """Slide 'Nine real-GPU checks': 3 x 3 tiles, laptop gateway, pool on Modal (CHANGELOG steps 146, 150, 151)."""
    fig, ax = plt.subplots(figsize=(16, 7.0))
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 3)
    ax.axis("off")
    for k, (case, what, res) in enumerate(CHECKS):
        col, row = k % 3, k // 3
        x, y = col + 0.04, 2 - row + 0.06
        ax.add_patch(FancyBboxPatch((x, y), 0.92, 0.86, boxstyle="round,pad=0,rounding_size=0.06",
                                    fc=LIGHT["sage"], ec=SAGE, lw=2))
        ax.text(x + 0.07, y + 0.68, case, fontsize=34, fontweight="bold", color=SAGE, va="center")
        ax.text(x + 0.22, y + 0.68, what, fontsize=21, fontweight="bold", va="center")
        ax.text(x + 0.07, y + 0.3, res, fontsize=17, va="center", linespacing=1.35)
    save(fig, "checks")


def fig_aws_gates():
    """Slide 'AWS: A and D pass; B and H miss their gates': where each case ran and its verdict
    (docs/notes/42-aws-serverless-results.md, CHANGELOG steps 141, 142 and 159; laptop: steps 146, 150, 151)."""
    cases = ["A cold start", "B overload", "D idle", "H batch of 200"]
    cols = ["laptop gateway,\npool on Modal", "AWS,\nbefore the fix", "AWS,\nafter the fix (#211)"]
    cells = {  # (row, col): (verdict, detail)
        (0, 0): ("PASS", "200 after 60 s"),
        (1, 0): ("PASS", "capacity 8 to 16"),
        (2, 0): ("PASS", "back to 0"),
        (3, 0): ("PASS", "200 of 200 in 28 s"),
        (0, 1): ("PASS", "200 after 28 s"),
        (2, 1): ("PASS", ""),
        (1, 2): ("FAIL", "71 % of 193 chats 200\n(gate 80 %)"),
        (2, 2): ("FAIL", "invariant: capacity\n1-2 ticks behind"),
        (3, 2): ("FAIL", "194 of 200 in 1,800 s\n0 failed, slow"),
    }
    fig, ax = plt.subplots(figsize=(16, 6.6))
    ax.set_xlim(-1.3, 3)
    ax.set_ylim(4.4, -0.3)
    ax.axis("off")
    for j, c in enumerate(cols):
        ax.text(j + 0.5, -0.05, c, ha="center", va="center", fontsize=19, fontweight="bold")
    for i, r in enumerate(cases):
        ax.text(-0.08, i + 0.75, r, ha="right", va="center", fontsize=20, fontweight="bold")
        for j in range(3):
            v = cells.get((i, j))
            fc, ec = (LIGHT["sage"], SAGE) if v and v[0] == "PASS" else (LIGHT["red"], RED) if v else ("#F4F4F4", "#DDDDDD")
            ax.add_patch(FancyBboxPatch((j + 0.04, i + 0.36), 0.92, 0.8, boxstyle="round,pad=0,rounding_size=0.05",
                                        fc=fc, ec=ec, lw=2))
            if v:
                ax.text(j + 0.5, i + 0.56, v[0], ha="center", va="center", fontsize=20, fontweight="bold", color=ec)
                ax.text(j + 0.5, i + 0.88, v[1], ha="center", va="center", fontsize=15, linespacing=1.2)
            else:
                ax.text(j + 0.5, i + 0.76, "not run", ha="center", va="center", fontsize=15, color=GREY)
    save(fig, "aws-gates")


def fig_per_gpu():
    """Slide 'Users per GPU and per dollar': standard edge per GPU and per USD per hour, 1 / 2 / 4 L4
    (docs/report/figures/data/ch10-capacity.csv; USD 0.80 per L4-hour, GPU only)."""
    cap = {r["layout"]: r for r in rows(DATA / "ch10-capacity.csv") if r["tier"] == "standard"}
    lay = ["1xL4", "2xL4", "4xL4"]
    labels = [
        "1 x L4\n~225 borderline\n(3 seeds)",
        "2 x L4\n640 holds\n(3 seeds)",
        "4 x L4\n1,200 holds\n(1,500: 1 seed)",
    ]
    fig, (a, b) = plt.subplots(1, 2, figsize=(16, 6.2))
    for ax, key, title in [(a, "per_gpu", "users per GPU"), (b, "per_usd_h", "users per USD per hour")]:
        v = [float(cap[k][key]) for k in lay]
        bars = ax.bar(range(3), v, color=[BLUE, RED, BLUE], width=0.58)
        for bb, x in zip(bars, v):
            ax.text(bb.get_x() + bb.get_width() / 2, x + 8, f"~{round(x):,}", ha="center", fontsize=24, fontweight="bold")
        ax.set_xticks(range(3), labels, fontsize=15)
        ax.set_ylim(0, 470)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "per-gpu")


ALL = [
    fig_4v,
    fig_bytes,
    fig_tech_scorecard,
    fig_engines_l4,
    fig_offload8,
    fig_vllm_offload,
    fig_sim_vs_box,
    fig_coldstart_user,
    fig_checks,
    fig_aws_gates,
    fig_per_gpu,
    fig_lengths,
    fig_arrivals,
    fig_classes,
    fig_prefill_decode,
    fig_engines,
    fig_roofline,
    fig_paper_vs_measured,
    fig_techniques,
    fig_precision,
    fig_prefix,
    fig_attainment,
    fig_capacity,
    fig_box,
    fig_layouts,
    fig_moe_lora,
    fig_hicache,
    fig_architecture,
    fig_ttft_budget,
    fig_autoscale,
    fig_snapshot,
    fig_gateway_slo,
    fig_cost,
]

if __name__ == "__main__":
    for f in ALL:
        f()

"""Chapter 7 figures: KV bytes and pools, tiers, HiCache against radix, prediction against measurement, retention,
break-even, PD time budget. Reads docs/report/figures/data/ch07-*.csv (written by ch07_extract.py). Run from docs/report/figures/src:
    python ch07_figs.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from style import DATA, plt, save

BLUE, ORANGE, GREEN, PINK, YELLOW, SKY, GREY, RED = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#666666", "#B2182B"
HC = pd.read_csv(DATA / "ch07-hicache.csv")
KVB = pd.read_csv(DATA / "ch07-kv-bytes.csv")
POOLS = pd.read_csv(DATA / "ch07-pools.csv")
SIM = pd.read_csv(DATA / "ch07-sim-offload.csv")
PRED = pd.read_csv(DATA / "ch07-prediction.csv")
PDB = pd.read_csv(DATA / "ch07-pd-budget.csv")
THINK_MEAN_MIN = 351.5 / 60  # Chapter 3 / note 13
THINK_P90_MIN = 1570 / 60  # note 20 section 2 (draws of the load generator)
PREFILL_US, RELOAD_US = 197.0, 3.0  # note 12 section 4 (measured); note 20 header (estimate: 72 KiB over about 25 GB/s)


def fmt(n: float) -> str:
    return f"{n:,.0f}"


# ---- 1. KV bytes per token and pool sizes ------------------------------------------------------------------------------
def fig_kv_bytes():
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 2.9), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.75})
    labels, vals, cols, hat = [], [], [], []
    for _, r in KVB.iterrows():
        dt = {2: "bf16", 1: "FP8"}[r.bytes_per_element]
        lab = f"{r.model} {dt}" if r.model.startswith("Qwen3-4B") else f"{r.model} ({r.attention})"
        labels.append(lab)
        vals.append(r.bytes_per_token)
        cols.append(BLUE if r.model.startswith("Qwen3-4B") else "#BBBBBB")
        hat.append("//" if r.bytes_per_element == 1 else "")
    y = np.arange(len(vals))[::-1]
    a.barh(y, vals, color=cols, edgecolor="#333333", lw=0.7, hatch=None)
    for yi, v, h in zip(y, vals, hat):
        a.text(v + 4000, yi, fmt(v), va="center", fontsize=7.2)
    for p, h in zip(a.patches, hat):
        p.set_hatch(h)
    a.set_yticks(y)
    a.set_yticklabels(labels, fontsize=7.2)
    a.set_xlim(0, 360000)
    a.set_xticks([0, 100000, 200000, 300000])
    a.set_xticklabels(["0", "100k", "200k", "300k"])
    a.set_xlabel("KV bytes per token")
    a.set_title("(a) bytes per token (computed)", loc="left")
    a.grid(axis="y", visible=False)
    names = ["GPU pool\n(1 x L4)", "host pool\n8 GB", "host pool\n64 GB"]
    tok = POOLS.tokens.values
    x = np.arange(3)
    b.bar(x, tok, color=[BLUE, "#BBBBBB", SKY], edgecolor="#333333", lw=0.7, hatch=["", "//", ""])
    for xi, t, g in zip(x, tok, POOLS.gb):
        b.text(xi, t + 18000, f"{fmt(t)}\n{g:.1f} GB", ha="center", fontsize=7.0)
    b.set_xticks(x)
    b.set_xticklabels(names, fontsize=7.2)
    b.set_ylim(0, 1.1e6)
    b.set_yticks([0, 250000, 500000, 750000, 1000000])
    b.set_yticklabels(["0", "250k", "500k", "750k", "1,000k"])
    b.set_ylabel("tokens of KV (FP8)")
    b.set_title("(b) pools of one L4 run", loc="left")
    save(fig, "fig-ch07-kv-bytes.png")


# ---- 2. tier diagram ---------------------------------------------------------------------------------------------------
def box(ax, x, y, w, h, text, fc="#F2F2F2", ec="#333333", fs=7.0, bold=False, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=0.6", fc=fc, ec=ec, lw=0.9, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", linespacing=1.3)


def arrow(ax, x1, y1, x2, y2, ls="-", color="#333333", lw=1.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9, lw=lw, color=color, ls=ls))


def fig_tiers():
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.axis("off")
    box(ax, 1, 34, 24, 16, "GPU memory\n24 GB, 300 GB/s\nKV pool of our L4 runs:\n200,084 tokens (14.8 GB)", fc="#DCE9F5", bold=False)
    box(ax, 38, 34, 24, 16, "host memory (DRAM)\nHiCache pool of 64 GB:\n868,056 tokens\n(8 GB: 108,506 tokens)", fc="#DDEFE6")
    box(ax, 75, 34, 24, 16, "local disk, network store,\nother nodes\nnot used in our runs", fc="#FFFFFF", ls="--")
    arrow(ax, 25.8, 45, 37.2, 45)
    arrow(ax, 37.2, 39, 25.8, 39)
    arrow(ax, 62.8, 45, 74.2, 45, ls="--")
    arrow(ax, 74.2, 39, 62.8, 39, ls="--")
    ax.text(31.5, 47.2, "evict", ha="center", fontsize=6.6)
    ax.text(31.5, 35.4, "hit", ha="center", fontsize=6.6)
    ax.text(68.5, 47.2, "evict", ha="center", fontsize=6.6, color=GREY)
    ax.text(68.5, 35.4, "hit", ha="center", fontsize=6.6, color=GREY)
    ax.text(31.5, 53, "PCIe 4.0 x16: 25 GB/s peak (datasheet);\n12.7 down, 12.3 up measured (probe)", ha="center", fontsize=6.4, color=GREY)
    ax.text(68.5, 53, "NVMe or network;\nNIXL, Mooncake store, 3FS", ha="center", fontsize=6.4, color=GREY)
    ax.text(1, 31, "Names of the tiers in each framework (from the documentation):", fontsize=6.6, fontweight="bold", ha="left")
    rows = [
        (25.5, "vLLM", "hashed blocks", "OffloadingConnector", "fs, S3, P2P (tiering spec)"),
        (21.5, "SGLang", "radix tree", "HiCache L2", "HiCache L3: mooncake, hf3fs, nixl, file"),
        (17.5, "TensorRT-LLM", "block reuse", "host_cache_size", "none in the pages read"),
        (13.5, "Dynamo KVBM", "G1", "G2 pinned CPU", "G3 NVMe or NFS, G4 object store"),
    ]
    ax.text(1, 27.3, "framework", fontsize=6.4, fontweight="bold")
    ax.text(19, 27.3, "GPU tier", fontsize=6.4, fontweight="bold")
    ax.text(40, 27.3, "host tier", fontsize=6.4, fontweight="bold")
    ax.text(62, 27.3, "below the host", fontsize=6.4, fontweight="bold")
    for yy, n, g, h, d in rows:
        ax.text(1, yy - 3.0, n, fontsize=6.4, va="center")
        ax.text(19, yy - 3.0, g, fontsize=6.0, va="center")
        ax.text(40, yy - 3.0, h, fontsize=6.0, va="center")
        ax.text(62, yy - 3.0, d, fontsize=6.0, va="center")
    ax.plot([1, 99], [25.0, 25.0], color="#999999", lw=0.5)
    ax.text(1, 4.6, "Per token that has to come back up (our L4): prefill 197 μs, measured; reload 3 μs,\n"
            "estimated (73,728 bytes over 25 GB/s). A GPU-to-GPU copy measured 5.83 GB/s.",
            fontsize=6.3, ha="left", va="center", color=GREY, linespacing=1.4)
    ax.text(1, 0.4, "A hit in a lower tier costs a copy, a miss costs a prefill.", fontsize=6.3, ha="left")
    save(fig, "fig-ch07-tiers.png")


# ---- 3. HiCache against radix ------------------------------------------------------------------------------------------
def fig_hicache():
    fig, axs = plt.subplots(1, 3, figsize=(6.8, 2.7), gridspec_kw={"wspace": 0.42})
    specs = [("hit", "prefix hit (% of prompt tokens)", 100, "%"), ("busy", "prefill busy (s of prefill per s)", 1, ""), ("standard", "standard attainment", 1, "")]
    titles = ["(a) prefix hit", "(b) prefill busy (modelled)", "(c) standard tier"]
    for ax, (col, ylabel, scale, unit), t in zip(axs, specs, titles):
        for i, u in enumerate((260, 520)):
            for j, (v, c, h) in enumerate((("radix only", "#BBBBBB", ""), ("HiCache 64 GB", BLUE, "//"))):
                val = HC[(HC.users == u) & (HC.variant == v)][col].iloc[0] * scale
                x = i + (j - 0.5) * 0.38
                ax.bar(x, val, width=0.36, color=c, edgecolor="#333333", lw=0.7, hatch=h, label=v if i == 0 else None)
                txt = f"{val:.1f}" if col == "hit" else f"{val:.3f}"
                ax.text(x, val + (0.012 * (100 if scale == 100 else 1)), txt, ha="center", fontsize=5.6)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["U = 260", "U = 520"])
        ax.set_title(t, loc="left")
        ax.set_ylabel(ylabel, fontsize=7.2)
    axs[0].set_ylim(0, 50)
    axs[1].set_ylim(0, 0.58)
    axs[2].set_ylim(0, 1.08)
    axs[2].axhline(0.90, color=RED, lw=0.9)
    axs[2].text(1.52, 0.915, "0.90", color=RED, fontsize=6.4, ha="right")
    axs[0].legend(loc="upper right", fontsize=6.4, frameon=False)
    save(fig, "fig-ch07-hicache.png")


# ---- 4. prediction against measurement ---------------------------------------------------------------------------------
def fig_prediction():
    fig, axs = plt.subplots(1, 3, figsize=(6.8, 2.8), gridspec_kw={"wspace": 0.5, "width_ratios": [1, 1, 1.25]})
    m = HC.set_index(["variant", "users"])
    # (a) hit with 64 GB: predicted (note 20 3e) vs measured
    ax = axs[0]
    p260 = PRED[(PRED.case == "1xL4 U260") & (PRED.warmup_min == 20)].iloc[0]
    p520a, p520b = PRED[(PRED.case == "1xL4 U520") & (PRED.warmup_min == 5)].iloc[0], PRED[(PRED.case == "1xL4 U520") & (PRED.warmup_min == 60)].iloc[0]
    ax.errorbar([0], [p260.hit_host64_pct], yerr=0, fmt="s", color=ORANGE, ms=6, mfc="white", label="prediction (note 20)")
    ax.plot([1, 1], [p520a.hit_host64_pct, p520b.hit_host64_pct], color=ORANGE, lw=3.0, solid_capstyle="butt")
    ax.plot([0, 1], [m.loc[("HiCache 64 GB", 260)].hit * 100, m.loc[("HiCache 64 GB", 520)].hit * 100], "o", color=BLUE, ms=6, label="measured, 1 seed")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["U = 260", "U = 520"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(0, 45)
    ax.set_ylabel("hit with 64 GB host (%)", fontsize=7.2)
    ax.set_title("(a) hit", loc="left")
    ax.legend(loc="lower right", fontsize=6.0, frameon=False)
    # (b) busy change
    ax = axs[1]
    ax.plot([0], [p260.busy_change_pct], "s", color=ORANGE, ms=6, mfc="white")
    ax.plot([1, 1], [p520a.busy_change_pct, p520b.busy_change_pct], color=ORANGE, lw=3.0, solid_capstyle="butt")
    mb = [(m.loc[("HiCache 64 GB", u)].busy / m.loc[("radix only", u)].busy - 1) * 100 for u in (260, 520)]
    ax.plot([0, 1], mb, "o", color=BLUE, ms=6)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["U = 260", "U = 520"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(-30, 0)
    ax.set_ylabel("prefill busy change (%)", fontsize=7.2)
    ax.set_title("(b) busy", loc="left")
    # (c) curve vs host size (simulation, steady state) and measured
    ax = axs[2]
    for u, c, mk in ((260, BLUE, "o"), (520, ORANGE, "s")):
        d = SIM[SIM.users == u]
        ax.plot(d.host_gb, d.busy_change_pct, color=c, marker=mk, ms=4, lw=1.1, ls="--" if u == 520 else "-", label=f"simulation U = {u}")
    ax.plot([64, 64], mb, "*", color="black", ms=9, label="measured at 64 GB")
    ax.annotate("8 GB: the simulation\nfinds no host hits", xy=(8, 0), xytext=(14, 8), fontsize=6.2, arrowprops=dict(arrowstyle="-", lw=0.6, color=GREY), annotation_clip=False)
    ax.set_xlim(0, 135)
    ax.set_ylim(-36, 12)
    ax.set_xticks([0, 16, 32, 64, 128])
    ax.set_xlabel("host pool (GB)")
    ax.set_ylabel("prefill busy change (%)", fontsize=7.2)
    ax.set_title("(c) against pool size", loc="left")
    ax.legend(loc="lower left", fontsize=5.8, frameon=False)
    save(fig, "fig-ch07-prediction.png")


# ---- 5. retention ------------------------------------------------------------------------------------------------------
def fig_retention():
    fig, ax = plt.subplots(figsize=(6.4, 2.2))
    names = ["GPU pool (200,084 tokens)", "host pool 8 GB (108,506 tokens)", "host pool 64 GB (868,056 tokens)"]
    v = POOLS.minutes_at_u260.values
    y = np.arange(3)[::-1]
    ax.barh(y, v, color=[BLUE, "#BBBBBB", SKY], edgecolor="#333333", lw=0.7, hatch=["", "//", ""], height=0.55)
    for yi, vi in zip(y, v):
        ax.text(vi + 0.3, yi, f"{vi:.1f} min", va="center", fontsize=7.2, zorder=5, bbox=dict(fc="white", ec="none", pad=1.0))
    ax.axvline(THINK_MEAN_MIN, color=RED, lw=1.1, ls="--")
    ax.axvline(THINK_P90_MIN, color=RED, lw=1.1, ls=":")
    ax.text(THINK_MEAN_MIN + 0.3, 2.62, "mean think time 5.9 min", color=RED, fontsize=6.8, va="center")
    ax.text(THINK_P90_MIN - 0.3, 2.62, "p90 26.2 min", color=RED, fontsize=6.8, va="center", ha="right")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=7.2)
    ax.set_xlim(0, 30)
    ax.set_ylim(-0.5, 2.95)
    ax.set_xlabel("minutes of new KV traffic the pool holds at U = 260 (modelled, 841 tokens per second)")
    ax.grid(axis="y", visible=False)
    save(fig, "fig-ch07-retention.png")


# ---- 6. break-even -----------------------------------------------------------------------------------------------------
def fig_breakeven():
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 2.7), gridspec_kw={"wspace": 0.45, "width_ratios": [1, 1.2]})
    names = ["prefill of\none token", "reload of\none token", "reload,\n10x slower"]
    v = [PREFILL_US, RELOAD_US, RELOAD_US * 10]
    a.bar(range(3), v, color=[ORANGE, GREEN, GREEN], edgecolor="#333333", lw=0.7, hatch=["", "//", "//"])
    for i, x in enumerate(v):
        a.text(i, x * 1.12, f"{x:.0f} μs", ha="center", fontsize=7)
    a.set_yscale("log")
    a.set_ylim(1, 600)
    a.set_yticks([1, 10, 100], ["1", "10", "100"])
    a.set_xticks(range(3))
    a.set_xticklabels(names, fontsize=7)
    a.set_ylabel("microseconds per token")
    a.set_title("(a) per token", loc="left")
    a.grid(axis="x", visible=False)
    rows = []
    for u in (260, 520):
        r = HC[(HC.users == u) & (HC.variant == "radix only")].iloc[0]
        h = HC[(HC.users == u) & (HC.variant == "HiCache 64 GB")].iloc[0]
        moved = r.uncached_tok_per_s - h.uncached_tok_per_s
        rows.append((u, moved * PREFILL_US * 1e-6, moved * RELOAD_US * 1e-6, moved * RELOAD_US * 10e-6))
    w = 0.26
    for i, (u, s, r1, r10) in enumerate(rows):
        for j, (val, c, hh) in enumerate(((s, ORANGE, ""), (r1, GREEN, "//"), (r10, GREEN, "xx"))):
            x = i + (j - 1) * w
            b.bar(x, val, width=w * 0.92, color=c, edgecolor="#333333", lw=0.7, hatch=hh)
            b.text(x, val * 1.12, f"{val:.4f}" if val < 0.01 else f"{val:.3f}", ha="center", fontsize=6.0, rotation=90, va="bottom")
    b.set_yscale("log")
    b.set_ylim(1e-4, 0.5)
    b.set_yticks([1e-4, 1e-3, 1e-2, 1e-1], ["0.0001", "0.001", "0.01", "0.1"])
    b.set_xticks([0, 1])
    b.set_xticklabels(["U = 260", "U = 520"])
    b.set_ylabel("GPU-seconds per second")
    b.set_title("(b) per second of our runs", loc="left")
    b.grid(axis="x", visible=False)
    from matplotlib.patches import Patch
    b.legend(handles=[Patch(fc=ORANGE, ec="#333", label="prefill avoided, 197 μs"), Patch(fc=GREEN, ec="#333", hatch="//", label="reload, 3 μs"), Patch(fc=GREEN, ec="#333", hatch="xx", label="reload, 30 μs")],
             fontsize=5.8, frameon=False, loc="upper left", ncol=1)
    save(fig, "fig-ch07-breakeven.png")


# ---- 7. PD time budget -------------------------------------------------------------------------------------------------
def fig_pd_budget():
    fig, ax = plt.subplots(figsize=(6.8, 2.6))
    items = [
        ("prefill of 2,004 tokens, empty L4", 394.788, None, "mod"),
        ("copy of 141 MiB at 25 GB/s (peak)", 5.91, None, "mod"),
        ("copy at 12.7 GB/s (GPU to host probe)", 11.63, None, "mod"),
        ("copy at 5.83 GB/s (GPU to GPU probe)", 25.34, None, "mod"),
        ("transfer seen at the router (run 16d)", 30.0, None, "meas"),
        ("median wait for the prefill GPU, 400-520 users", 900.0, 4000.0, "meas"),
        ("median wait for the prefill GPU, 800+ users", 85000.0, 315000.0, "meas"),
    ]
    y = np.arange(len(items))[::-1]
    for yi, (n, lo, hi, kind) in zip(y, items):
        c = ORANGE if "wait" in n else (BLUE if kind == "meas" else "#BBBBBB")
        hatch = "//" if kind == "mod" else ""
        if hi is None:
            ax.barh(yi, lo, color=c, edgecolor="#333333", lw=0.7, hatch=hatch, height=0.6)
            ax.text(lo * 1.15, yi, f"{lo:,.0f} ms" if lo >= 100 else f"{lo:.1f} ms", va="center", fontsize=7)
        else:
            ax.barh(yi, lo, color=c, edgecolor="#333333", lw=0.7, height=0.6)
            ax.barh(yi, hi - lo, left=lo, color=c, edgecolor="#333333", lw=0.7, height=0.6, alpha=0.45)
            ax.text(hi * 1.15, yi, f"{lo / 1000:g} to {hi / 1000:g} s", va="center", fontsize=7)
    ax.set_xscale("log")
    ax.set_xlim(2, 2e6)
    ax.set_xticks([10, 100, 1e3, 1e4, 1e5, 1e6], ["10 ms", "100 ms", "1 s", "10 s", "100 s", "1,000 s"])
    ax.set_yticks(y)
    ax.set_yticklabels([i[0] for i in items], fontsize=7.2)
    ax.set_xlabel("time per request (log scale); hatched = modelled from a speed, plain = measured")
    ax.grid(axis="y", visible=False)
    save(fig, "fig-ch07-pd-budget.png")


if __name__ == "__main__":
    fig_kv_bytes()
    fig_tiers()
    fig_hicache()
    fig_prediction()
    fig_retention()
    fig_breakeven()
    fig_pd_budget()

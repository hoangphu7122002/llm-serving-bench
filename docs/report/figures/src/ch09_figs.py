"""Chapter 9 figures. Re-draw with:  python3 docs/report/figures/src/ch09_figs.py   (after ch09_extract.py)

Inputs : docs/report/figures/data/ch09-*.csv (see data/SOURCES.txt) and the constants below, each with its source.
Outputs: docs/report/figures/fig-ch09-*.png
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

from style import DATA, plt, save

BLUE, ORANGE, GREEN, PINK, GREY, RED = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#666666", "#B2182B"
LAY_COLOR = {"1xL4": BLUE, "2xL4": ORANGE, "4xL4": GREEN}
LAY_LABEL = {"1xL4": r"1 $\times$ L4", "2xL4": r"2 $\times$ L4", "4xL4": r"4 $\times$ L4"}
GPUS = {"1xL4": 1, "2xL4": 2, "4xL4": 4}
TIERS = ("strict", "standard", "relaxed")

# ---- constants with sources ------------------------------------------------------------------------------------
# Base price of the report: Modal list price, GPU only (CPU and memory are billed separately by Modal and are NOT in the base).
PRICE_L4_GPU = 0.80      # GPU only: 0.000222 USD/s x 3600 (note 39; docs/ops/runbook-gpu-session-modal.md; scripts/vendors/modal/accounts.py)
PRICE_L40S_GPU = 1.95    # GPU only (runbook-gpu-session-modal.md; accounts.py)
# Sensitivity only: the runbook adds 0.32 USD/h for the 4 CPU cores and 16 GiB of each container (0.80 + 0.32 = 1.12, exact since
# CHANGELOG step 198; L40S about 2.3). The 1.1 of docs/reports/final-capacity-summary.md is the same number rounded, there without a basis.
PRICE_L4_ALLIN = 1.12
PRICE_L40S_ALLIN = 2.3
BEST_CASE_TPS = 1122     # SGLang, 1 x L4, 32 streams, 100-200 token prompts, no think time (note 21, session 20a)
CYCLE_S = 354.5          # 351.5 s mean think time + 3 s wait (note 12)
EST = {"bf16 Triton,\nPyTorch sampler": 201, "+ FlashInfer,\nmixed chunk": 214, "+ FP8 weights\nand KV cache": 498}  # capacity search over C (notes 06, 07)

cur = pd.read_csv(DATA / "ch09-curves.csv")
cls = pd.read_csv(DATA / "ch09-class.csv")
seeds = pd.read_csv(DATA / "ch09-per-seed.csv")
direct = pd.read_csv(DATA / "ch09-direct-bf16.csv")
abl = pd.read_csv(DATA / "ch09-ablation.csv")
rates = pd.read_csv(DATA / "ch09-edge-rates.csv")

# standard-tier edge: highest level that holds and lowest level above it that fails (final-capacity-summary.md)
EDGE = {  # layout: tier -> (holds, fails)
    "1xL4": {"standard": (225, 260), "relaxed": (260, 560), "strict": (None, 150)},
    "2xL4": {"standard": (640, 800), "relaxed": (800, 1100), "strict": (None, 400)},
    "4xL4": {"standard": (1200, 1500), "relaxed": (1800, 2400), "strict": (None, 800)},
}


def fig_tier_curves():
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.7), sharey=True)
    for ax, t in zip(axes, TIERS):
        for lay, g in cur.groupby("layout", sort=False):
            g = g.sort_values("per_gpu")
            g = g[g.per_gpu <= 600]  # keep every line inside the axes (1 x L4 at 750 and 900 users lie off the scale)
            x, y = g.per_gpu.to_numpy(), g[t].to_numpy()
            sd = g[t + "_sd"].fillna(0).to_numpy()
            ax.plot(x, y, "-", color=LAY_COLOR[lay], lw=1.1, alpha=0.9)
            ok = g[t + "_pass"].to_numpy()
            ax.errorbar(x[ok], y[ok], yerr=sd[ok], fmt="o", ms=4.2, color=LAY_COLOR[lay], capsize=2, lw=0.8)
            ax.errorbar(x[~ok], y[~ok], yerr=sd[~ok], fmt="o", ms=4.2, mfc="white", color=LAY_COLOR[lay], capsize=2, lw=0.8)
        ax.axhline(0.90, color=RED, lw=0.9, ls="--")
        ax.set_title(t, loc="left")
        ax.set_xlabel("users per GPU")
        ax.set_xlim(0, 620)
        ax.set_ylim(0, 1.03)
    axes[0].set_ylabel("share of requests meeting the tier")
    h = [Line2D([0], [0], color=LAY_COLOR[k], marker="o", ms=4, lw=1.1, label=LAY_LABEL[k]) for k in LAY_COLOR]
    h += [Line2D([0], [0], color="k", marker="o", mfc="white", ls="", ms=4, label="open: fails the rule"), Line2D([0], [0], color=RED, ls="--", lw=0.9, label="0.90")]
    fig.legend(handles=h, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    save(fig, "fig-ch09-tier-curves.png")


def fig_edges():
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.9, 2.9))
    width = 0.26
    for i, lay in enumerate(EDGE):
        n = GPUS[lay]
        for j, t in enumerate(TIERS):
            holds, fails = EDGE[lay][t]
            if holds is None:
                continue
            for ax, den in ((a, n), (b, n * PRICE_L4_GPU)):
                x = j + (i - 1) * width
                hv, fv = holds / den, fails / den
                ax.bar(x, hv, width * 0.92, color=LAY_COLOR[lay], edgecolor="k", lw=0.5)
                ax.bar(x, fv - hv, width * 0.92, bottom=hv, color="white", edgecolor=LAY_COLOR[lay], hatch="////", lw=0.5)
    for ax, lab in ((a, "users per GPU"), (b, "users per USD per hour")):
        ax.set_xticks(range(3))
        ax.set_xticklabels(TIERS)
        ax.set_ylabel(lab)
        ax.grid(axis="x", visible=False)
        ax.set_xlim(-0.6, 2.5)
        ax.text(0, ax.get_ylim()[1] * 0.04, "no layout\npasses", ha="center", va="bottom", fontsize=7.5)
    a.set_ylim(0, 640)
    b.set_ylim(0, 800)
    a.texts[0].set_y(25)
    b.texts[0].set_y(22)
    h = [Patch(fc=LAY_COLOR[k], ec="k", lw=0.5, label=LAY_LABEL[k]) for k in LAY_COLOR]
    h.append(Patch(fc="white", ec=GREY, hatch="////", label="up to the lowest level that fails"))
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout()
    save(fig, "fig-ch09-edges.png")


def cost_numbers():
    """USD per 100 users per hour and per million output tokens at the standard edge (one value per layout)."""
    e = {"1xL4": 225, "2xL4": 640, "4xL4": 1200}
    out = {}
    for lay, u in e.items():
        n = GPUS[lay]
        out[lay] = dict(users=u, per100_allin=n * PRICE_L4_ALLIN / u * 100, per100_gpu=n * PRICE_L4_GPU / u * 100)
    l40 = {"1xL40S SGLang": 1434, "1xL40S vLLM": 1602}
    for k, u in l40.items():
        out[k] = dict(users=u, per100_allin=PRICE_L40S_ALLIN / u * 100, per100_gpu=PRICE_L40S_GPU / u * 100)
    return out


def tok_cost(lay, tps):
    price = {"1xL4": PRICE_L4_GPU, "2xL4": 2 * PRICE_L4_GPU, "4xL4": 4 * PRICE_L4_GPU, "L40S": PRICE_L40S_GPU}[lay]
    return price / (tps * 3600 / 1e6)


def fig_cost():
    c = cost_numbers()
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.9, 2.9), gridspec_kw={"width_ratios": [1.25, 1]})
    names = ["1xL4", "2xL4", "4xL4", "1xL40S SGLang", "1xL40S vLLM"]
    lab = [r"1 $\times$ L4", r"2 $\times$ L4", r"4 $\times$ L4", "L40S\nSGLang", "L40S\nvLLM"]
    x = np.arange(len(names))
    a.bar(x - 0.19, [c[n]["per100_gpu"] for n in names], 0.36, color=[LAY_COLOR.get(n, PINK) for n in names], edgecolor="k", lw=0.5, label="GPU only (0.80 / 1.95 USD per hour), base")
    a.bar(x + 0.19, [c[n]["per100_allin"] for n in names], 0.36, color="white", edgecolor=[LAY_COLOR.get(n, PINK) for n in names], hatch="////", lw=0.6, label="with CPU and RAM (1.12 / about 2.3 USD per hour)")
    for xi, n in zip(x, names):
        a.text(xi - 0.19, c[n]["per100_gpu"] + 0.01, f"{c[n]['per100_gpu']:.2f}", ha="center", va="bottom", fontsize=6.8)
        a.text(xi + 0.19, c[n]["per100_allin"] + 0.01, f"{c[n]['per100_allin']:.2f}", ha="center", va="bottom", fontsize=6.8)
    a.set_xticks(x)
    a.set_xticklabels(lab, fontsize=7.5)
    a.set_ylabel("USD per hour per 100 users")
    a.set_ylim(0, 0.68)
    a.legend(fontsize=6.8, frameon=False, loc="upper right")
    a.grid(axis="x", visible=False)
    # (b) cost per million output tokens at the edge, measured token rate
    r = rates.set_index(["layout"])
    vals = [("1xL4", r.loc["1xL4"].query("users == 225").tok_per_s if False else rates[(rates.layout == "1xL4") & (rates.users == 225)].tok_per_s.iloc[0]),
            ("2xL4", rates[(rates.layout == "2xL4")].tok_per_s.iloc[0]),
            ("4xL4", rates[(rates.layout == "4xL4")].tok_per_s.iloc[0]),
            ("L40S", rates[rates.layout == "1xL40S SGLang"].tok_per_s.iloc[0])]
    bl = [r"1 $\times$ L4", r"2 $\times$ L4", r"4 $\times$ L4", "L40S"]
    cs = [tok_cost(k, v) for k, v in vals] + [tok_cost("1xL4", BEST_CASE_TPS)]
    cols = [BLUE, ORANGE, GREEN, PINK, "white"]
    xb = np.arange(5)
    b.bar(xb, cs, 0.6, color=cols, edgecolor=["k"] * 4 + [BLUE], hatch=["", "", "", "", "////"], lw=0.6)
    for xi, v in zip(xb, cs):
        b.text(xi, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    b.set_xticks(xb)
    b.set_xticklabels(bl + [r"1 $\times$ L4" + "\nbest case"], fontsize=7.2)
    b.set_ylabel("USD per million output tokens")
    b.set_ylim(0, 4.6)
    b.grid(axis="x", visible=False)
    a.set_title("(a) per 100 users", loc="left", fontsize=8.5)
    b.set_title("(b) per output token at the edge", loc="left", fontsize=8.5)
    fig.tight_layout()
    save(fig, "fig-ch09-cost.png")
    return c, cs


def fig_class():
    sel = [("12a", 260, "1xL4"), ("15f", 640, "2xL4"), ("18m", 1200, "4xL4")]
    ccol = {"chat": "#4C78A8", "rag": "#F58518", "code": "#54A24B"}
    hat = {"chat": "", "rag": "//", "code": ".."}
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.6), sharey=True)
    for ax, t in zip(axes, TIERS):
        for i, (sid, u, lay) in enumerate(sel):
            row = cls[(cls.session == sid) & (cls.users == u) & (cls.tier == t)].iloc[0]
            for j, k in enumerate(("chat", "rag", "code")):
                ax.bar(i + (j - 1) * 0.27, row[k], 0.25, yerr=row[k + "_sd"], color=ccol[k], hatch=hat[k], edgecolor="k", lw=0.4, capsize=1.5, error_kw=dict(lw=0.7))
        ax.axhline(0.90, color=RED, lw=0.9, ls="--")
        ax.set_xticks(range(3))
        ax.set_xticklabels([r"1 $\times$ L4" + "\n260", r"2 $\times$ L4" + "\n640", r"4 $\times$ L4" + "\n1,200"], fontsize=7.5)
        ax.set_title(t, loc="left")
        ax.set_ylim(0, 1.08)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("share of the class meeting the tier")
    h = [Patch(fc=ccol[k], ec="k", lw=0.4, hatch=hat[k], label=k) for k in ccol]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout()
    save(fig, "fig-ch09-class.png")


def gateway_points():
    """Gateway run (CHANGELOG step 152): users U, standard, relaxed, strict range, and requests in flight by Eq. (1)."""
    R, Z = 1.8, 20.0
    pts = []
    for u, std, rel in ((4, 0.73, 1.00), (8, 0.83, 1.00), (16, 0.83, 0.96), (32, 0.87, 1.00)):
        pts.append(dict(u=u, standard=std, relaxed=rel, c=u * R / (R + Z)))
    return pts


def fig_gateway():
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.9, 2.9), gridspec_kw={"width_ratios": [1.2, 1]})
    d = direct[direct.c <= 8]
    a.plot(d.c, d["standard_shift0.0"], "-o", color=BLUE, ms=4, lw=1.1, label="direct, bf16 engine (session 3)")
    a.plot(d.c, d["standard_shift0.31"], "--s", color=BLUE, mfc="white", ms=4, lw=1.0, label="direct, TTFT + 0.31 s (modelled)")
    pts = gateway_points()
    a.plot([p["c"] for p in pts], [p["standard"] for p in pts], "o", color=ORANGE, ms=5.5, label="through the gateway (step 152)")
    for p in pts:
        off, ha = ((-5, -12), "right") if p["u"] == 32 else ((4, -9), "left")
        a.annotate(f"U={p['u']}", (p["c"], p["standard"]), textcoords="offset points", xytext=off, ha=ha, fontsize=7, color=ORANGE)
    a.axhline(0.90, color=RED, lw=0.9, ls="--")
    a.set_xlabel("requests in flight $C$")
    a.set_ylabel("standard-tier attainment")
    a.set_xlim(0, 8.4)
    a.set_ylim(0.45, 1.02)
    a.legend(fontsize=6.8, frameon=False, loc="lower left")
    a.set_title("(a) standard tier", loc="left", fontsize=8.5)
    # (b) TTFT
    x = np.arange(3)
    dd = direct[direct.c.isin([1, 2, 3])]
    b.bar(x - 0.2, dd.ttft_p50, 0.38, color=BLUE, edgecolor="k", lw=0.5, label="p50")
    b.bar(x + 0.2, dd.ttft_p95, 0.38, color="white", edgecolor=BLUE, hatch="////", lw=0.6, label="p95")
    b.set_xticks(x)
    b.set_xticklabels([f"direct\n$C$ = {int(c)}" for c in dd.c], fontsize=7.5)
    b.axhspan(0.45, 0.47, color=ORANGE, alpha=0.9, lw=0)
    b.axhspan(1.26, 1.35, color=ORANGE, alpha=0.9, lw=0)
    b.set_ylabel("TTFT (s)")
    b.set_ylim(0, 1.95)
    hh = [Patch(fc=BLUE, ec="k", lw=0.5, label="direct p50"), Patch(fc="white", ec=BLUE, hatch="////", label="direct p95"),
          Patch(fc=ORANGE, label="gateway p50 (0.45 to 0.47 s)"), Patch(fc=ORANGE, alpha=0.9, label="gateway p95 (1.26 to 1.35 s)")]
    b.legend(handles=hh, fontsize=6.4, frameon=False, loc="upper left")
    b.set_ylim(0, 2.3)
    b.grid(axis="x", visible=False)
    b.set_title("(b) time to first token", loc="left", fontsize=8.5)
    fig.tight_layout()
    save(fig, "fig-ch09-gateway.png")


def fig_model():
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    groups = [r"1 $\times$ L4", r"2 $\times$ L4 (per GPU)", r"4 $\times$ L4 (per GPU)", r"1 $\times$ L40S"]
    paper = [5301, 5301, 5301, 19087]
    sim = [159, 159, 159, 1906]
    meas = [225, 320, 300, 1434]
    meas_hi = [260, 400, 375, 1518]
    x = np.arange(4)
    w = 0.26
    ax.bar(x - w, paper, w * 0.95, color="white", edgecolor=GREY, hatch="////", lw=0.6, label="paper model (datasheet)")
    ax.bar(x, sim, w * 0.95, color="#BBBBBB", edgecolor="k", lw=0.5, label="calibrated queue simulator")
    ax.bar(x + w, meas, w * 0.95, color=[BLUE, ORANGE, GREEN, PINK], edgecolor="k", lw=0.5, label="measured (highest level that holds)")
    for xi, lo, hi in zip(x + w, meas, meas_hi):
        ax.plot([xi, xi], [lo, hi], color="k", lw=1.2)
        ax.plot([xi - 0.04, xi + 0.04], [hi, hi], color="k", lw=1.2)
    for xi, p, m in zip(x, paper, meas):
        ax.text(xi - w, p * 1.12, f"{p:,}", ha="center", fontsize=7)
        ax.text(xi, sim[int(xi)] * 1.12, f"{sim[int(xi)]:,}", ha="center", fontsize=7)
        ax.text(xi + w, meas_hi[int(xi)] * 1.12, f"{m:,}", ha="center", fontsize=7)
        ax.text(xi - w, p * 2.1, f"{p / m:.0f}" + r"$\times$", ha="center", fontsize=7.5, color=RED)
    ax.set_yscale("log")
    ax.set_ylim(80, 90000)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=8)
    ax.set_ylabel("users per GPU at the standard tier (log)")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, "fig-ch09-model.png")


def fig_ablation():
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.9, 3.9), gridspec_kw={"width_ratios": [1, 1.05]})
    for ax, panel, title in ((a, "single", "(a) one GPU: techniques and add-ons"), (b, "layout", "(b) engines and layouts")):
        d = abl[abl.panel == panel].reset_index(drop=True)
        y = np.arange(len(d))[::-1]
        keep = d.delta_pts > 0
        ax.axvspan(-5, 5, color="#DDDDDD", alpha=0.7, lw=0)
        ax.barh(y, d.delta_pts, 0.62, color=[GREEN if k else "white" for k in keep], edgecolor=[GREEN if k else RED for k in keep], hatch=["" if k else "////" for k in keep], lw=0.7)
        ax.set_yticks(y)
        short = [s.split(",")[0] if panel == "single" else s for s in d.label]
        ax.set_yticklabels([s.replace(" (against", "\n(against").replace("2xL4", r"2 $\times$ L4").replace("4xL4", r"4 $\times$ L4") for s in d.label], fontsize=6.0)
        ax.axvline(0, color="k", lw=0.8)
        for yi, v in zip(y, d.delta_pts):
            ax.text(v + (1.0 if v >= 0 else -1.0), yi, f"{v:+.1f}", va="center", ha="left" if v >= 0 else "right", fontsize=6.3)
        ax.set_xlabel("change of standard attainment (points)")
        ax.set_title(title, loc="left", fontsize=8.5)
        ax.grid(axis="y", visible=False)
    a.set_xlim(-60, 17)
    b.set_xlim(-105, 14)
    fig.tight_layout()
    save(fig, "fig-ch09-ablation.png")


def fig_ladder():
    fig, ax = plt.subplots(figsize=(6.8, 3.0))
    labels = list(EST) + ["FP8 + chunk 256\nvalidated, 1 $\\times$ L4", r"2 $\times$ L4" + "\nper GPU", r"4 $\times$ L4" + "\nper GPU"]
    vals = list(EST.values()) + [225, 320, 300]
    x = np.arange(len(vals))
    for xi, v in zip(x[:3], vals[:3]):
        ax.bar(xi, v, 0.62, color="white", edgecolor=BLUE, hatch="////", lw=0.7)
    ax.bar(x[3], vals[3], 0.62, color=BLUE, edgecolor="k", lw=0.6)
    ax.bar(x[4], vals[4], 0.62, color=ORANGE, edgecolor="k", lw=0.6)
    ax.bar(x[5], vals[5], 0.62, color=GREEN, edgecolor="k", lw=0.6)
    for xi, v in zip(x, vals):
        ax.text(xi, v + 8, f"{v:,}", ha="center", fontsize=7.5)
    ax.annotate("", xy=(2.85, 262), xytext=(2.1, 470), arrowprops=dict(arrowstyle="->", lw=0.9, color=RED, connectionstyle="arc3,rad=-0.2"))
    ax.text(2.55, 410, "498 / 225 = 2.2", color=RED, fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("users at the standard tier (per GPU)")
    ax.set_ylim(0, 560)
    ax.grid(axis="x", visible=False)
    h = [Patch(fc="white", ec=BLUE, hatch="////", label="capacity search over $C$ and Eq. 1 (estimate)"), Patch(fc=BLUE, ec="k", lw=0.6, label="validated with real think time (3 seeds)")]
    ax.legend(handles=h, fontsize=7, frameon=False, loc="upper right")
    fig.tight_layout()
    save(fig, "fig-ch09-ladder.png")


def edges_at_ratio():
    """Highest measured level (per GPU) whose mean attainment of the final layout reaches p."""
    out = {}
    for lay, g in cur.groupby("layout"):
        for p in (0.80, 0.85, 0.90):
            ok = g[g.standard >= p]
            out[(lay, p)] = (ok.per_gpu.max() if len(ok) else np.nan, ok.users.max() if len(ok) else np.nan)
    return out


def fig_sensitivity():
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.8))
    a, b, c = axes
    # (a) price
    p = np.linspace(0.3, 1.6, 100)
    for lay, u in (("1xL4", 225), ("2xL4", 640), ("4xL4", 1200)):
        a.plot(p, u / (GPUS[lay] * p), color=LAY_COLOR[lay], lw=1.2, label=LAY_LABEL[lay])
    for pv, ls in ((0.80, "-"), (PRICE_L4_ALLIN, "--")):
        a.axvline(pv, color=GREY, ls=ls, lw=0.9)
    a.text(0.79, 1140, "0.80\nbase", fontsize=7, color=GREY, va="top", ha="right")
    a.text(1.14, 1140, "1.12 with\nCPU, RAM", fontsize=7, color=GREY, va="top")
    a.set_xlabel("USD per GPU-hour")
    a.set_ylabel("users per USD per hour")
    a.set_ylim(0, 1150)
    a.legend(fontsize=6.8, frameon=False, loc="center right")
    a.set_title("(a) price", loc="left", fontsize=8.5)
    # (b) think time
    z = np.logspace(np.log10(20), np.log10(1500), 100)
    for lay, u in (("1xL4", 225), ("2xL4", 640), ("4xL4", 1200)):
        b.plot(z, u * (3 + z) / CYCLE_S, color=LAY_COLOR[lay], lw=1.2)
        b.plot([351.5], [u], "o", color=LAY_COLOR[lay], ms=4)
    for zv, name in ((30, "30 s"), (103, "103 s")):
        b.axvline(zv, color=GREY, ls=":", lw=0.9)
        b.text(zv * 1.05, 12, name, fontsize=6.8, color=GREY, rotation=90, va="bottom")
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_xlabel("mean think time $Z$ (s)")
    b.set_ylabel("users at the standard edge")
    b.set_title("(b) think time (modelled)", loc="left", fontsize=8.5)
    # (c) pass ratio
    er = edges_at_ratio()
    xs = np.arange(3)
    for j, p_ in enumerate((0.80, 0.85, 0.90)):
        vals = [er[(lay, p_)][0] for lay in ("1xL4", "2xL4", "4xL4")]
        c.bar(xs + (j - 1) * 0.27, vals, 0.25, color=[LAY_COLOR[k] for k in ("1xL4", "2xL4", "4xL4")], alpha=[0.45, 0.7, 1.0][j], edgecolor="k", lw=0.4)
        for xi, v in zip(xs + (j - 1) * 0.27, vals):
            c.text(xi, v + 6, f"{p_:.2f}"[1:], fontsize=5.8, ha="center")
    c.set_xticks(xs)
    c.set_xticklabels([r"1 $\times$ L4", r"2 $\times$ L4", r"4 $\times$ L4"], fontsize=7.5)
    c.set_ylabel("users per GPU")
    c.set_xlabel("pass ratio .80, .85, .90", fontsize=8)
    c.set_ylim(0, 540)
    c.grid(axis="x", visible=False)
    c.set_title("(c) pass ratio", loc="left", fontsize=8.5)
    fig.tight_layout()
    save(fig, "fig-ch09-sensitivity.png")
    return er


def fig_seeds():
    fig, ax = plt.subplots(figsize=(6.8, 2.9))
    levels = [("1xL4", "SGLang", 225), ("1xL4", "SGLang", 260), ("1xL4", "vLLM", 320), ("2xL4", "SGLang", 520), ("2xL4", "SGLang", 640), ("2xL4", "SGLang", 800), ("4xL4", "SGLang", 1200)]
    for i, (lay, eng, u) in enumerate(levels):
        d = seeds[(seeds.layout == lay) & (seeds.engine == eng) & (seeds.users == u)].sort_values("seed")
        v = d.standard.to_numpy()
        m, s = v.mean(), v.std(ddof=1)
        col = LAY_COLOR[lay]
        ax.scatter([i - 0.18, i, i + 0.18][: len(v)], v, color=col, s=16, zorder=3)
        ax.plot([i - 0.3, i + 0.3], [m, m], color="k", lw=1.2)
        ax.plot([i - 0.3, i + 0.3], [m - s, m - s], color="k", lw=0.9, ls=":")
        ax.text(i, 0.770, f"{m:.3f}\n$\\pm${s:.3f}", ha="center", fontsize=6.6)
    ax.axhline(0.90, color=RED, lw=0.9, ls="--")
    ax.set_xticks(range(len(levels)))
    ax.set_xticklabels([f"{LAY_LABEL[l]}\n{e if e == 'vLLM' else ''}\n{u:,}".replace("\n\n", "\n") for l, e, u in levels], fontsize=7)
    ax.set_ylabel("standard attainment per seed")
    ax.set_ylim(0.76, 0.975)
    ax.grid(axis="x", visible=False)
    h = [Line2D([0], [0], color="k", lw=1.2, label="mean"), Line2D([0], [0], color="k", lw=0.9, ls=":", label="mean minus sd (pass rule)"), Line2D([0], [0], color=RED, ls="--", lw=0.9, label="0.90")]
    ax.legend(handles=h, fontsize=7, frameon=False, loc="upper right", ncol=3)
    fig.tight_layout()
    save(fig, "fig-ch09-seeds.png")


if __name__ == "__main__":
    fig_tier_curves()
    fig_edges()
    c, cs = fig_cost()
    print({k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in c.items()}, [round(x, 2) for x in cs])
    fig_class()
    fig_gateway()
    fig_model()
    fig_ablation()
    fig_ladder()
    er = fig_sensitivity()
    print({k: v for k, v in er.items()})
    fig_seeds()

"""Chapter 3 figures. Re-draw with:  python3 docs/report/figures/src/ch03_figs.py

Inputs : results/traces/*.csv (committed outputs of the seven analysis steps) and docs/report/figures/data/ch03-*.csv
         (made by ch03_extract.py from the Parquet, or copied from notes 32 and 40; see data/SOURCES.txt).
Outputs: docs/report/figures/fig-ch03-*.png
"""
from __future__ import annotations

import random
import sys

import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.colors import LogNorm
from matplotlib.ticker import FuncFormatter

from style import CLASSES, CLS_COLOR, DATA, REPO, SRC_COLOR, SRC_STYLE, TRACES, plt, save

SOURCES = ["azure-conv", "azure-code", "burstgpt"]
pd_csv = pd.read_csv(TRACES / "prefill_decode.csv")


def human(x, _=None):
    return f"{x:,.0f}"


# ------------------------------------------------------------------ 1. pipeline diagram
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 66)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#F2F2F2", ec="#333333", fs=7.4, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8", fc=fc, ec=ec, lw=0.9))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", linespacing=1.25)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9, lw=0.9, color="#333333"))

    def line(xs, ys):
        ax.plot(xs, ys, color="#333333", lw=0.9, solid_capstyle="butt")

    # raw sources -> Step 0 -> parquet
    names = ("azure-conv.csv\n27.30 M rows", "azure-code.csv\n16.80 M rows", "burstgpt.csv\n5.34 M rows")
    for i, name in enumerate(names):
        y = 53 - i * 8.5
        box(1, y, 19, 6.5, name, fc="#FFFFFF", fs=7)
        arrow(20.6, y + 3.25, 26.4, 51)
    ax.text(10.5, 62, "3 raw CSV files", ha="center", fontsize=8, fontweight="bold")
    box(27, 44, 18, 14, "Step 0\nclean + unify\ndrops 0.39 M\nBurstGPT rows\n(a length <= 0)", fc="#DDEBF7")
    arrow(45.6, 51, 52.4, 51)
    box(53, 44, 25, 14, "requests.parquet\n49,063,752 rows\n353 MB", fc="#FFFFFF", fs=7.2)
    ax.text(89, 58, "one schema", ha="center", fontsize=8, fontweight="bold")
    ax.text(89, 51, "ts, source, kind,\nin_tok, out_tok,\nsession_id,\nelapsed_s", ha="center", va="center", fontsize=6.6, linespacing=1.3)

    # parquet -> bus -> six step boxes
    steps = [
        ("Step 1\nlengths", "p50 / p90 / p99\nCDFs"),
        ("Step 2\nclasses", "chat / rag / code\n+ k-means"),
        ("Step 3\nprefill/decode", "token share and\nGPU-time share"),
        ("Step 4\narrivals", "per minute, peak,\ngap CV"),
        ("Step 5\nsessions", "turns, history,\nprefix potential"),
        ("Step 6\nthink time Z", "gap between\ntwo turns"),
    ]
    cx = [1 + i * 16.4 + 7.3 for i in range(6)]
    line([66, 66], [43.7, 35.2])
    ax.text(68, 40.3, "each step reads the Parquet,\nwrites a CSV + a figure", fontsize=6.8, style="italic", va="center")
    line([cx[0], cx[-1]], [35.2, 35.2])
    for i, (t, d) in enumerate(steps):
        x = 1 + i * 16.4
        box(x, 19, 14.6, 14, "", fc="#E2F0D9")
        ax.text(x + 7.3, 29.6, t, ha="center", va="center", fontsize=7, fontweight="bold", linespacing=1.2)
        ax.text(x + 7.3, 23, d, ha="center", va="center", fontsize=6.1, linespacing=1.25)
        arrow(cx[i], 35.2, cx[i], 33.6)
        line([cx[i], cx[i]], [18.7, 14])
    line([cx[0], cx[-1]], [14, 14])
    arrow(50, 14, 50, 9.2)
    box(24, 3.5, 52, 5.5, "Step 7: workload spec (YAML) + validation (KS test)", fc="#FCE4D6", bold=True, fs=7.4)
    ax.text(50, 0.8, "drives every capacity run", ha="center", va="center", fontsize=7, style="italic")
    save(fig, "fig-ch03-pipeline.png")


# ------------------------------------------------------------------ 2. CDFs
def fig_cdf():
    d = pd.read_csv(DATA / "ch03-cdf.csv")
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.9), sharey=True)
    for ax, m, ttl, syn in zip(axs, ("in_tok", "out_tok"), ("Prompt tokens", "Output tokens"), (1000, 250)):
        for s in SOURCES:
            x = d[(d.source == s) & (d.measure == m)]
            ax.plot(x.x, x.cdf, color=SRC_COLOR[s], ls=SRC_STYLE[s], lw=1.8, label=s)
        ax.axvline(syn, color="black", lw=1, ls="-.")
        ax.text(syn * 1.15, 0.04, f"old synthetic\nworkload ({syn:,})", fontsize=7.5, va="bottom")
        ax.axhline(0.5, color="gray", lw=0.7)
        ax.set_xscale("log")
        ax.set_xlabel(f"{ttl.lower()} per request (log scale)")
        ax.set_title(f"CDF of {ttl.lower()}")
    axs[0].set_ylabel("share of requests with length $\\leq x$")
    axs[0].legend(loc="upper left", frameon=False)
    axs[0].text(1.2, 0.52, "median", fontsize=7.5, color="gray")
    save(fig, "fig-ch03-lengths-cdf.png")


# ------------------------------------------------------------------ 3. heatmaps
def fig_heatmap():
    h = pd.read_csv(DATA / "ch03-hist2d.csv")
    fig, axs = plt.subplots(1, 3, figsize=(6.8, 2.7), sharey=True)
    vmax = h["count"].max()
    ed = np.unique(np.concatenate([h.in_lo, h.in_hi, h.out_lo, h.out_hi])).astype(float)
    n = len(ed) - 1
    for ax, s in zip(axs, SOURCES):
        t = h[h.source == s]
        H = np.zeros((n, n))
        ii = np.searchsorted(ed, t.in_lo.values)
        jj = np.searchsorted(ed, t.out_lo.values)
        H[ii, jj] = t["count"].values
        m = ax.pcolormesh(ed, ed, np.where(H.T > 0, H.T, np.nan), norm=LogNorm(vmin=1, vmax=vmax), cmap="viridis", rasterized=True)
        ax.plot([1000], [250], marker="*", color="red", ms=9, mec="white", mew=0.5)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(s)
        ax.set_xlabel("prompt tokens")
        ax.set_xlim(1, 2e5)
        ax.set_ylim(1, 2e4)
        ax.grid(False)
    axs[0].set_ylabel("output tokens")
    cb = fig.colorbar(m, ax=axs, fraction=0.03, pad=0.02)
    cb.set_label("requests per bin")
    axs[2].text(1.3e3, 330, "old synthetic\n1,000 x 250", color="red", fontsize=7, va="bottom",
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=1))
    save(fig, "fig-ch03-lengths-heatmap.png")


# ------------------------------------------------------------------ 4. long tail (Lorenz)
def fig_longtail():
    d = pd.read_csv(DATA / "ch03-lorenz.csv")
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    for s in SOURCES + ["all"]:
        x = d[d.source == s]
        ax.plot(x.top_share_of_requests * 100, x.share_of_prompt_tokens * 100, lw=2 if s == "all" else 1.6,
                color="black" if s == "all" else SRC_COLOR[s], ls="-" if s == "all" else SRC_STYLE[s], label=s if s != "all" else "all three pooled")
    ax.plot([1e-3, 100], [1e-3, 100], color="gray", lw=0.8)
    ax.text(0.03, 0.025, "equal share (no tail)", fontsize=7.5, color="gray", rotation=22)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-3, 100)
    ax.set_ylim(1e-3, 105)
    ax.set_xlabel("longest x % of requests (by prompt length)")
    ax.set_ylabel("share of all prompt tokens (%)")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    pt = d[(d.source == "all") & (np.isclose(d.top_share_of_requests, 0.10))].share_of_prompt_tokens.iloc[0] * 100
    ax.plot([10], [pt], "ko", ms=5)
    ax.annotate(f"longest 10 % of requests\n= {pt:.1f} % of prompt tokens", xy=(10, pt), xytext=(0.12, 38), fontsize=7.8,
                arrowprops=dict(arrowstyle="-", lw=0.7))
    ax.legend(loc="lower right", frameon=False)
    save(fig, "fig-ch03-long-tail.png")


# ------------------------------------------------------------------ 5. classes
def fig_classes():
    c = pd.read_csv(TRACES / "classes.csv")
    smp = pd.read_csv(DATA / "ch03-class-sample.csv")
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 3.1), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axs[0]
    order = ["all", "azure-conv", "azure-code", "burstgpt"]
    bottom = np.zeros(4)
    cnt = c[c.source != "all"].groupby(["source", "class"])["count"].sum()
    tot = {s: (cnt.sum() if s == "all" else cnt[s].sum()) for s in order}
    for k in CLASSES:
        n = np.array([cnt.xs(k, level="class").sum() if s == "all" else cnt.get((s, k), 0) for s in order], float)
        v = n / np.array([tot[s] for s in order], float)
        ax.bar(range(4), v * 100, bottom=bottom * 100, color=CLS_COLOR[k], label=k, width=0.7)
        for i in range(4):
            lab = f"{round(v[i] * 1000 + 1e-9) / 10:.1f}"  # half-up on the exact count ratio (8.35 -> 8.4)
            if v[i] > 0.04:
                ax.text(i, (bottom[i] + v[i] / 2) * 100, lab, ha="center", va="center", fontsize=7.5, color="white")
            elif v[i] > 0:
                ax.annotate(lab, xy=(i + 0.35, (bottom[i] + v[i] / 2) * 100), xytext=(i + 0.5, 88), fontsize=7, ha="center",
                            arrowprops=dict(arrowstyle="-", lw=0.6))
        bottom += v
    ax.set_xticks(range(4))
    ax.set_xticklabels(["pooled", "azure-\nconv", "azure-\ncode", "burst-\ngpt"])
    ax.set_ylabel("share of requests (%)")
    ax.set_title("Class share per source", pad=16)
    ax.set_ylim(0, 100)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=3, frameon=False, fontsize=7.5, handlelength=1.0, columnspacing=0.8)
    ax.grid(False)
    ax = axs[1]
    s = smp.sample(14000, random_state=0)
    for k in ("chat", "code", "rag"):
        t = s[s["class"] == k]
        ax.scatter(t.in_tok, t.out_tok, s=2.2, alpha=0.35, color=CLS_COLOR[k], label=k, rasterized=True, linewidths=0)
    wb = dict(fc="white", ec="none", alpha=0.9, pad=1.5)
    ax.axvline(2048, color="black", ls="--", lw=0.9)
    ax.axhline(100, color="black", ls="--", lw=0.9)
    ax.text(2400, 1.3, "prompt >= 2,048", fontsize=7.5, bbox=wb)
    ax.text(1.3, 112, "output <= 100", fontsize=7.5, bbox=wb)
    ax.annotate("rag", xy=(6000, 35), xytext=(3.5e4, 400), color=CLS_COLOR["rag"], fontsize=10, fontweight="bold", ha="center", va="center", bbox=wb,
                arrowprops=dict(arrowstyle="-|>", color="black", lw=0.8))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("prompt tokens")
    ax.set_ylabel("output tokens")
    ax.set_title("The rule on 14,000 sampled requests")
    ax.set_xlim(1, 2e5)
    ax.legend(loc="upper left", markerscale=4, frameon=False, fontsize=7.5)
    save(fig, "fig-ch03-classes.png")


# ------------------------------------------------------------------ 6. prefill vs decode, per class (three ways to count)
VARIANT = {"bf16-datasheet": ("GPU time, datasheet (bf16)", "#E69F00"), "fp8-calibrated": ("GPU time, calibrated (FP8, note 12)", "#B2182B")}


def fig_prefill_decode():
    sh = pd.read_csv(DATA / "ch03-pd-shares.csv").set_index(["variant", "class"])
    names = ["chat", "rag", "code", "all"]
    fig, ax = plt.subplots(figsize=(6.2, 2.5))
    x = np.arange(4)
    series = [("tokens", "#7F7F7F", [sh.loc[("bf16-datasheet", n), "prefill_token_share"] for n in names])]
    for v, (lab, col) in VARIANT.items():
        series.append((lab, col, [sh.loc[(v, n), "prefill_time_share"] for n in names]))
    for k, (lab, col, vals) in enumerate(series):
        bars = ax.bar(x + (k - 1) * 0.27, np.array(vals) * 100, 0.26, color=col, label=lab)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.0f}", ha="center", fontsize=7.2)
    ax.axhline(50, color="black", lw=0.8, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(["chat", "rag", "code", "pooled"])
    ax.set_ylim(0, 108)
    ax.set_ylabel("prefill share (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=7.2, frameon=False, handlelength=1.0, columnspacing=1.0)
    ax.grid(False)
    save(fig, "fig-ch03-prefill-decode.png")


# ------------------------------------------------------------------ 7. request mix and prefill share by hour of day
def fig_hour_mix():
    t = pd_csv.pivot_table(index="hour_utc", columns="class", values="requests", aggfunc="sum")[list(CLASSES)] / 1e6
    hh = pd.read_csv(DATA / "ch03-pd-hourly.csv")
    fig, axs = plt.subplots(1, 2, figsize=(6.9, 2.9))
    ax = axs[0]
    bottom = np.zeros(24)
    for k in CLASSES:
        ax.bar(t.index, t[k], bottom=bottom, color=CLS_COLOR[k], label=k, width=0.8)
        bottom += t[k].values
    ax.set_xlabel("hour of day (trace clock)")
    ax.set_ylabel("requests, all days (millions)")
    ax.set_xticks(range(0, 24, 4))
    ax.set_title("Requests by class and code share")
    ax2 = ax.twinx()
    ax2.plot(t.index, t["code"] / t.sum(axis=1) * 100, color="black", marker="o", ms=2.5, lw=1.2, label="code share (right)")
    ax2.set_ylabel("code share of requests (%)")
    ax2.set_ylim(0, 60)
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, frameon=False, fontsize=7.0,
              handlelength=1.0, columnspacing=0.8)
    ax = axs[1]
    tok = hh[hh.variant == "bf16-datasheet"]
    ax.plot(tok.hour, tok.pooled_token_share * 100, color="#7F7F7F", lw=1.8, label="tokens")
    for v, (lab, col) in VARIANT.items():
        d = hh[hh.variant == v]
        ax.plot(d.hour, d.pooled_time_share * 100, color=col, lw=1.8, label=lab.replace("GPU time, ", "GPU time,\n"))
    ax.axhline(50, color="black", lw=0.8, ls=":")
    ax.set_xlabel("hour of day (trace clock)")
    ax.set_ylabel("prefill share, pooled (%)")
    ax.set_ylim(0, 105)
    ax.set_xticks(range(0, 24, 4))
    ax.set_title("Prefill share by hour of day")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False, fontsize=6.8, handlelength=1.2, columnspacing=0.8)
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig-ch03-hour-mix.png")


# ------------------------------------------------------------------ 8. arrivals over the trace
def fig_arrivals_long():
    h = pd.read_csv(DATA / "ch03-hourly.csv")
    fig, axs = plt.subplots(2, 1, figsize=(6.6, 4.3), gridspec_kw={"height_ratios": [1, 1]})
    ax = axs[0]
    for s in ("azure-conv", "azure-code"):
        t = h[h.source == s]
        ax.plot(t.hour / 24, t.requests / 60, color=SRC_COLOR[s], ls=SRC_STYLE[s], lw=1.4, label=s)
    ax.set_xlim(0, 7)
    ax.set_xlabel("day since trace start")
    ax.set_ylabel("requests per minute\n(hourly mean)")
    ax.set_title("Azure traces: one week, hour by hour")
    ax.legend(loc="upper left", frameon=False, ncol=2)
    ax.yaxis.set_major_formatter(FuncFormatter(human))
    ax = axs[1]
    t = h[h.source == "burstgpt"]
    full = pd.Series(0.0, index=range(int(t.hour.max()) + 1))
    full.loc[t.hour.values] = t.requests.values / 60
    ax.plot(full.index / 24, full.replace(0, np.nan), color=SRC_COLOR["burstgpt"], lw=0.8)
    ax.set_yscale("log")
    ax.set_xlim(0, 110)
    ax.set_xlabel("day since trace start")
    ax.set_ylabel("requests per minute\n(hourly mean, log)")
    ax.set_title("BurstGPT: 110 days (empty hours not drawn)")
    fig.tight_layout()
    save(fig, "fig-ch03-arrivals-long.png")


# ------------------------------------------------------------------ 9. one day and the folded daily profile
def fig_arrivals_day():
    m = pd.read_csv(DATA / "ch03-minutely-day3.csv")
    h = pd.read_csv(DATA / "ch03-hourly.csv")
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 3.0))
    ax = axs[0]
    for s in SOURCES:
        t = m[m.source == s]
        full = pd.Series(0.0, index=range(2 * 1440, 3 * 1440))
        full.loc[t.minute.values] = t.requests.values
        ax.plot((full.index - 2 * 1440) / 60, full.replace(0, np.nan), color=SRC_COLOR[s], lw=0.6, label=s)
    ax.set_yscale("log")
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 4))
    ax.set_xlabel("hour of day 3 of the trace")
    ax.set_ylabel("requests per minute (log)")
    ax.set_title("One day, minute by minute")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False, fontsize=7.2, columnspacing=1.0, handlelength=1.4)
    ax = axs[1]
    for s in SOURCES:
        t = h[h.source == s]
        n = int(t.hour.max()) + 1
        full = np.zeros(n)
        full[t.hour.values] = t.requests.values
        if s == "burstgpt":
            n = 2640
            full = np.concatenate([full, np.zeros(n - len(full))])
        hod = np.arange(n) % 24
        prof = np.array([full[hod == k].mean() for k in range(24)])
        ax.plot(range(24), prof / full.mean(), color=SRC_COLOR[s], ls=SRC_STYLE[s], marker="o", ms=3, lw=1.5, label=s)
    ax.axhline(1, color="black", lw=0.7)
    ax.set_xlabel("hour of day (trace clock)")
    ax.set_ylabel("load / mean load")
    ax.set_title("Daily profile (all days folded)")
    ax.set_xticks(range(0, 24, 4))
    fig.tight_layout(w_pad=2.5)
    save(fig, "fig-ch03-arrivals-day.png")


# ------------------------------------------------------------------ 10. bursts: per-second window and gaps
def fig_bursts():
    w = pd.read_csv(DATA / "ch03-persecond-window.csv")
    g = pd.read_csv(DATA / "ch03-gaps.csv")
    st = pd.read_csv(DATA / "ch03-gaps-stats.csv").set_index("source")
    fig, axs = plt.subplots(3, 2, figsize=(6.8, 5.2), gridspec_kw={"width_ratios": [1.15, 1]})
    for i, s in enumerate(SOURCES):
        ax = axs[i, 0]
        t = w[w.source == s]
        full = pd.Series(0, index=range(600))
        full.loc[t.second.values] = t.requests.values
        ax.fill_between(range(600), full.values, step="mid", color=SRC_COLOR[s], alpha=0.85, lw=0)
        ax.axhline(full.mean(), color="black", ls="--", lw=0.9)
        ax.text(598, full.mean(), f" mean {full.mean():.1f}/s", ha="right", va="bottom", fontsize=7.3, bbox=dict(fc="white", ec="none", alpha=0.9, pad=0.8))
        ax.set_ylabel("requests / s")
        ax.set_title(f"{s}: busiest hour, first 10 minutes", fontsize=8.5)
        ax.set_xlim(0, 600)
        if i == 2:
            ax.set_xlabel("seconds into the window")
        ax = axs[i, 1]
        t = g[g.source == s]
        mean = st.loc[s, "mean_s"]
        share = t["count"] / t.n_total * 100
        ex = (np.exp(-t.lo / mean) - np.exp(-t.hi / mean)) * 100
        xm = np.sqrt(t.lo * t.hi)
        ax.bar(xm, share, width=(t.hi - t.lo), color=SRC_COLOR[s], alpha=0.75, label="trace")
        ax.plot(xm, ex, color="black", lw=1.4, label="Poisson")
        ax.set_xscale("log")
        nz = t[t["count"] > 0]
        ax.set_xlim(t.lo.iloc[0], nz.hi.iloc[-1] * 1.5)
        ax.set_title(f"gaps between requests, CV = {st.loc[s, 'cv']:.2f}", fontsize=8.5)
        ax.set_ylabel("% of gaps per bin")
        if i == 2:
            ax.set_xlabel("gap between two requests (s, log)")
        if i == 0:
            ax.legend(frameon=False, fontsize=7.3, loc="upper right", handlelength=1.2)
        if s == "burstgpt":
            ax.annotate("gap = 0 s: 66.3 %\n(timestamps in whole seconds)", xy=(xm.iloc[0], share.iloc[0]),
                        xytext=(1e-2, share.iloc[0] * 0.75), fontsize=6.8, va="center",
                        bbox=dict(fc="white", ec="none", alpha=0.9, pad=1), arrowprops=dict(arrowstyle="-", lw=0.6))
    fig.tight_layout()
    save(fig, "fig-ch03-bursts.png")


# ------------------------------------------------------------------ 11. sessions
def fig_sessions():
    s = pd.read_csv(TRACES / "sessions.csv")
    t = s[s.section == "turns_per_session"]
    p = s[s.section == "per_turn"]
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 3.0))
    ax = axs[0]
    ax.bar(t.turn, t.sessions, color="#4C78A8", width=0.8)
    ax.set_yscale("log")
    ax.set_xlabel("turns in the session (20 = 20 or more)")
    ax.set_ylabel("sessions (log)")
    ax.set_title("Turns per session")
    ax2 = ax.twinx()
    ax2.plot(t.turn, t.cum_share * 100, color="#C00000", marker="o", ms=3, lw=1.4)
    ax2.set_ylabel("cumulative share of sessions (%)", color="#C00000")
    ax2.set_ylim(30, 102)
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    ax = axs[1]
    ax.plot(p.turn, p.mean_in_tok, color="#4C78A8", marker="o", ms=3.5, lw=1.6)
    ax.set_xlabel("turn number (20 = 20 or more)")
    ax.set_ylabel("mean prompt tokens", color="#4C78A8")
    ax.set_title("Prompt growth and re-sent history")
    ax.set_ylim(0, 1900)
    ax2 = ax.twinx()
    ax2.plot(p.turn, p.reusable_share * 100, color="#C00000", ls="--", marker="s", ms=3, lw=1.3)
    ax2.axhline(90.41, color="gray", lw=0.8, ls=":")
    ax2.text(12, 66, "dotted line:\noverall 90.4 %", fontsize=7.5, color="dimgray", va="center", ha="center", bbox=dict(fc="white", ec="none", alpha=0.9, pad=1))
    ax2.set_ylabel("prompt already seen in previous turn (%)", color="#C00000")
    ax2.set_ylim(0, 105)
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    fig.tight_layout()
    save(fig, "fig-ch03-sessions.png")


# ------------------------------------------------------------------ 12. think time
def fig_think():
    d = pd.read_csv(DATA / "ch03-think-hist.csv")
    xm = np.sqrt(d.lo * d.hi)
    fig, ax = plt.subplots(figsize=(6.2, 2.7))
    dens = d["count"] / d["count"].sum() * 100 / np.log10(d.hi / d.lo)  # % of gaps per decade: bins of unequal width compare
    ax.bar(xm, dens, width=(d.hi - d.lo), color="#4C78A8", alpha=0.85)
    ax.set_xscale("log")
    ax.set_xlim(0.9, 4000)
    ax.set_xlabel("think time Z (s, log scale)")
    ax.set_ylabel("% of gaps per decade of Z")
    ax2 = ax.twinx()
    ax2.plot(d.hi, d["count"].cumsum() / d["count"].sum(), color="#C00000", lw=1.6)
    ax2.set_ylabel("cumulative share", color="#C00000")
    ax2.set_ylim(0, 1.02)
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    ypos = {"median 103 s": 0.99, "mean 351.5 s": 0.56, "p90 1,032 s": 0.42}  # on ax2, below the red curve
    for v, lab, col in ((103, "median 103 s", "green"), (351.5, "mean 351.5 s", "black"), (1032, "p90 1,032 s", "#C00000")):
        ax.axvline(v, color=col, ls="--", lw=1)
        ax2.text(v * 1.12, ypos[lab], lab, fontsize=7.8, va="top", color=col, bbox=dict(fc="white", ec="none", alpha=0.9, pad=1), zorder=5)
    save(fig, "fig-ch03-think-time.png")


# ------------------------------------------------------------------ 13. spec vs trace
def fig_spec():
    sys.path.insert(0, str(REPO / "src"))
    from workload.spec.domain.spec import WorkloadSpec  # noqa: E402

    spec = WorkloadSpec.from_yaml((REPO / "workloads/specs/assistant-mix.yaml").read_text())
    tr = pd.read_csv(DATA / "ch03-spec-trace-sample.csv")
    ks = pd.read_csv(TRACES / "validation.csv")
    fig, axs = plt.subplots(2, 3, figsize=(6.9, 4.4), sharey=True)
    rng = random.Random(0)
    for j, c in enumerate(spec.classes):
        n = 20000
        gen = {"in_tok": np.array([c.first_tok.sample(rng) for _ in range(n)]), "out_tok": np.array([c.out_tok.sample(rng) for _ in range(n)])}
        for i, m in enumerate(("in_tok", "out_tok")):
            ax = axs[i, j]
            a = np.sort(tr[tr["class"] == c.name][m].values)
            b = np.sort(gen[m])
            ax.step(a, np.arange(1, len(a) + 1) / len(a), color="#0072B2", lw=1.6, label="trace")
            ax.step(b, np.arange(1, len(b) + 1) / len(b), color="#D55E00", lw=1.2, ls="--", label="spec (generated)")
            ax.set_xscale("log")
            k = ks[(ks["class"] == c.name) & (ks.measure == m)].ks.iloc[0]
            ax.set_title(f"{c.name}, {'prompt' if m == 'in_tok' else 'output'} (KS {k:.2f})", fontsize=8.3)
            ax.set_xlabel("tokens (log)" if i == 1 else "")
            if j == 0:
                ax.set_ylabel("share of requests $\\leq x$")
    h_, l_ = axs[0, 0].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(h_, l_, loc="lower center", ncol=2, frameon=False, fontsize=7.8, bbox_to_anchor=(0.5, -0.06))
    for ax, tk in ((axs[0, 1], [2000, 4000, 8000]), (axs[1, 1], [3, 10, 30, 100])):
        lo, hi = ax.get_xlim()
        ax.set_xticks(tk)
        ax.set_xlim(lo, hi)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    save(fig, "fig-ch03-spec-vs-trace.png")


# ------------------------------------------------------------------ 14. engines
def fig_engines():
    d = pd.read_csv(DATA / "ch03-engine-compare.csv")
    col = {"duckdb": "#E69F00", "polars": "#0072B2", "spark": "#999999"}
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.9))
    for ax, key, ylab, ttl in ((axs[0], "median_s", "median wall time (s, log)", "Time"), (axs[1], "peak_rss_mb", "peak memory (MB)", "Memory")):
        for k, e in enumerate(("duckdb", "polars", "spark")):
            v = [d[(d["query"] == q) & (d.engine == e)][key].iloc[0] for q in ("Q1", "Q2", "Q3")]
            bars = ax.bar(np.arange(3) + (k - 1) * 0.27, v, 0.26, color=col[e], label={"duckdb": "DuckDB", "polars": "Polars", "spark": "Spark"}[e])
            for b, val in zip(bars, v):
                ax.text(b.get_x() + b.get_width() / 2, val * (1.08 if key == "median_s" else 1) + (0 if key == "median_s" else 40),
                        f"{val:.2f}" if key == "median_s" else f"{val:,.0f}", ha="center", fontsize=6.3, rotation=90 if key != "median_s" else 0, va="bottom")
        ax.set_xticks(range(3))
        ax.set_xticklabels(["Q1\npercentiles", "Q2\nper minute", "Q3\nper hour of day"])
        ax.set_ylabel(ylab)
        ax.set_title(f"{ttl}, 49,063,752 rows, one laptop")
        ax.grid(False)
    axs[0].set_yscale("log")
    axs[0].set_ylim(0.1, 12)
    axs[1].set_ylim(0, 4800)
    axs[1].yaxis.set_major_formatter(human)
    axs[0].legend(frameon=False, fontsize=7.5, loc="upper right", ncol=3)
    fig.tight_layout()
    save(fig, "fig-ch03-engines.png")


# ------------------------------------------------------------------ 15. attainment by prompt length (note 32)
def fig_attainment():
    d = pd.read_csv(DATA / "ch03-attainment-by-length.csv")
    d = d[d.prompt_tokens != "all"]
    fig, ax = plt.subplots(figsize=(6.0, 2.9))
    x = np.arange(3)
    for k, (tier, colr) in enumerate((("strict", "#D55E00"), ("standard", "#0072B2"), ("relaxed", "#009E73"))):
        bars = ax.bar(x + (k - 1) * 0.27, d[tier], 0.26, color=colr, label=tier)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.2f}", ha="center", fontsize=7.5)
    ax.axhline(0.90, color="black", ls="--", lw=0.9, label="pass line 0.90")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{p} tokens\n(n = {n})" for p, n in zip(d.prompt_tokens, d.n)])
    ax.set_ylim(0, 1.3)
    ax.set_ylabel("share of requests meeting the tier")
    ax.set_title("1 × L4, 225 users, 3 seeds pooled: attainment by prompt length")
    ax.legend(frameon=False, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), fontsize=7.8)
    ax.grid(False)
    save(fig, "fig-ch03-attainment-by-length.png")


if __name__ == "__main__":
    only = set(sys.argv[1:])
    for name, fn in list(globals().items()):
        if name.startswith("fig_") and (not only or name[4:] in only):
            fn()

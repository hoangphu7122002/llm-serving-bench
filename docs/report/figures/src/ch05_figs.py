"""Chapter 5 figures. Re-draw with:  python3 docs/report/figures/src/ch05_figs.py   (after ch05_extract.py)

Inputs : docs/report/figures/data/ch05-*.csv (made by ch05_extract.py from results/runs/**, results/analysis/report/strict.txt and
         docs/results/results-slo-table.md; hand-copied note numbers are listed in data/SOURCES.txt)
Outputs: docs/report/figures/fig-ch05-*.png
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from style import DATA, plt, save

TIER_COLOR = {"strict": "#D55E00", "standard": "#0072B2", "relaxed": "#009E73"}
TIER_MARK = {"strict": "s", "standard": "o", "relaxed": "^"}
TIERS = ("strict", "standard", "relaxed")
ENG_COLOR = {"SGLang": "#0072B2", "vLLM": "#D55E00", "TensorRT-LLM": "#CC79A7"}
ENG_MARK = {"SGLang": "o", "vLLM": "s", "TensorRT-LLM": "^"}
GREY = "#7F7F7F"


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / name)


def passline(ax, y=0.90):
    ax.axhline(y, color="#333333", lw=0.8, ls=":", zorder=1)


# ------------------------------------------------------------------ 1. method
def fig_method():
    fig, ax = plt.subplots(figsize=(6.8, 3.3))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 58)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#F2F2F2", fs=7.2, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8", fc=fc, ec="#333333", lw=0.9))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", linespacing=1.3)

    def arrow(x1, y1, x2, y2, text=None, dy=1.6):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9, lw=0.9, color="#333333"))
        if text:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, text, ha="center", fontsize=6.4, style="italic")

    box(1, 34, 27, 20, "Load generator\nU users, each loops:\nsend  ->  wait R\n->  think Z  ->  send\nprompts from the\nassistant-mix spec", fc="#DDEBF7")
    box(40, 34, 25, 20, "Serving engine, 1 × L4\nSGLang / vLLM /\nTensorRT-LLM\nQwen3-4B-Instruct-2507\nFP8 or bf16", fc="#E2F0D9")
    box(75, 34, 24, 20, "Per request record\nsend time and the\ntime of every\nstreamed token\n(no failures dropped)", fc="#FFFFFF")
    arrow(28.6, 47, 39.4, 47, "OpenAI API,\nstreaming", dy=2.2)
    arrow(39.4, 41, 28.6, 41, "tokens", dy=-3.4)
    arrow(65.6, 44, 74.4, 44)
    box(75, 8, 24, 20, "TTFT = first token - send\nTPOT = (last - first)/(n-1)\nrequest passes a tier if\nBOTH limits hold\n(rag, code: TTFT × 2)", fc="#FFFFFF", fs=6.9)
    arrow(87, 33.4, 87, 28.6)
    box(40, 8, 25, 20, "Level result\nattainment = share of\nALL requests that pass\nlevel passes if\nattainment >= 0.90\n(3 seeds: mean - sd)", fc="#FCE4D6", fs=6.9)
    arrow(74.4, 18, 65.6, 18)
    box(1, 8, 27, 20, "Edge per tier\nlargest U that passes\n(tiers: Chapter 1,\nconfig/slo.yaml)", fc="#FFFFFF", fs=6.9)
    arrow(39.4, 18, 28.6, 18)
    ax.text(50, 2.6, "Little's law links the two views:  U = C × (R + Z) / R   (C = requests in flight inside the engine)", ha="center", fontsize=7, style="italic")
    save(fig, "fig-ch05-method.png")


# ------------------------------------------------------------------ 2. baseline
def fig_baseline():
    c = read("ch05-capacity-c.csv")
    b = c[c.series == "bf16 triton+pytorch"]
    s = read("ch05-baseline-synthetic.csv")
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.9))
    ax = axs[0]
    for t in TIERS:
        ax.plot(b.C, b[t], marker=TIER_MARK[t], ms=4, color=TIER_COLOR[t], label=t)
    passline(ax)
    ax.set_xlabel("requests in flight C (think time 0)")
    ax.set_ylabel("share of requests inside the tier")
    ax.set_title("(a) bf16, assistant mix", loc="left")
    ax.set_ylim(0, 1.04)
    ax.set_xticks([1, 2, 3, 4, 8, 10, 12, 16])
    ax.legend(loc="center right", frameon=False)
    ax.annotate("standard: C = 3\n(~201 users)", xy=(3, 0.917), xytext=(5.2, 0.8), fontsize=7.5, arrowprops=dict(arrowstyle="-", lw=0.7))
    ax = axs[1]
    for t in TIERS:
        ax.plot(s.U, s[t], marker=TIER_MARK[t], ms=4, color=TIER_COLOR[t], label=t)
    passline(ax)
    ax.set_xlabel("users U (think time 30 s)")
    ax.set_title("(b) bf16, synthetic 1,000 in / 250 out", loc="left")
    ax.set_ylim(-0.03, 1.04)
    ax.annotate("standard: 16 users\nrelaxed: 28 users", xy=(16, 0.966), xytext=(21, 0.62), fontsize=7.5, arrowprops=dict(arrowstyle="-", lw=0.7))
    fig.tight_layout()
    save(fig, "fig-ch05-baseline.png")


# ------------------------------------------------------------------ 3. ladder
def fig_ladder():
    slo = read("ch05-slo-rows.csv")
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 3.1), gridspec_kw=dict(width_ratios=[1, 1.15]))
    ax = axs[0]
    labels = ["bf16\ntriton +\nPyTorch", "+ FlashInfer\n+ mixed\nchunk", "+ FP8 weights\n+ FP8 KV"]
    vals = [201, 214, 498]
    ax.bar(range(3), vals, color=["#BBBBBB", "#999999", "#0072B2"], edgecolor="#333333", lw=0.7)
    for i, v in enumerate(vals):
        ax.text(i, v + 12, f"{v}", ha="center", fontsize=8)
    ax.set_xticks(range(3), labels, fontsize=7.2)
    ax.set_ylabel("users at the standard tier (Little's law)")
    ax.set_ylim(0, 600)
    ax.set_title("(a) estimate from the C search", loc="left")
    ax.grid(axis="x", alpha=0)
    ax = axs[1]
    d = slo[(slo.gpus == "1xL4")]
    ns = d[d.session.isin(["4d"]) | (d.session == "4")].copy()
    ns = ns[ns.config.str.contains("chunk") == False]  # noqa: E712
    ns = ns[ns.config.str.contains("cache") == False]  # noqa: E712
    ns = ns[ns.U >= 300]
    ns = ns.sort_values("U")
    ax.plot(ns.U, ns.standard, marker="s", ms=4, color="#999999", ls="--", label="FP8, default chunk, 1 seed")
    sg = d[d.config.str.startswith("sglang; fp8, kv fp8, chunk 256, flashinfer, mixed") & (d.config.str.len() == len("sglang; fp8, kv fp8, chunk 256, flashinfer, mixed"))]
    sg = sg[sg.session.isin(["8a", "4e", "12a", "24a"])]
    one = sg[sg.standard_sd.isna()].sort_values("U")
    three = sg[sg.standard_sd.notna()].sort_values("U")
    ax.plot(one.U, one.standard, marker="o", ms=4, mfc="white", color="#0072B2", lw=1.0, label="FP8 + chunk 256, 1 seed")
    ax.errorbar(three.U, three.standard, yerr=three.standard_sd, marker="o", ms=4.5, color="#0072B2", capsize=2.5, lw=0, elinewidth=1.1,
                label="FP8 + chunk 256, 3 seeds (mean ± sd)")
    passline(ax)
    ax.axvline(498, color="#999999", lw=0.8, ls="-.")
    ax.text(510, 0.97, "estimate: 498 users", fontsize=7, color="#555555")
    ax.set_xlabel("users U (real think time)")
    ax.set_ylabel("standard-tier attainment")
    ax.set_ylim(0, 1.04)
    ax.set_xlim(100, 950)
    ax.set_title("(b) the same steps, checked with real think time", loc="left")
    ax.legend(frameon=False, loc="lower left", fontsize=7)
    fig.tight_layout()
    save(fig, "fig-ch05-ladder.png")


# ------------------------------------------------------------------ 4. probe curves
def fig_probe():
    p = read("ch05-probe.csv")
    fig, axs = plt.subplots(2, 2, figsize=(6.8, 4.3), sharex="col")
    left = [("triton-pytorch", "triton + PyTorch sampling (baseline)", "#999999", "o", "-"), ("flashinfer-mixed", "FlashInfer + mixed chunk", "#0072B2", "s", "-"),
            ("flashinfer-chunk512-mixed", "FlashInfer + mixed + chunk 512", "#E69F00", "^", "--"), ("flashinfer-memfrac080", "FlashInfer, mem fraction 0.8", "#56B4E9", "v", ":"),
            ("eagle3-2507", "EAGLE3 speculative decoding", "#CC79A7", "D", "-.")]
    s3 = p[p.session == "3b"]
    for v, lab, col, mk, ls in left:
        d = s3[s3.variant == v]
        axs[0, 0].plot(d.C, d.att_standard, marker=mk, ms=4, color=col, ls=ls, label=lab)
        axs[1, 0].plot(d.C, d.itl_p99_ms, marker=mk, ms=4, color=col, ls=ls)
    right = [("4", "bf16", "bf16 (FlashInfer, mixed)", "#999999", "o", "-"), ("4", "fp8", "FP8 weights + KV", "#0072B2", "s", "-"), ("4", "fp8-chunk256", "FP8 + chunk 256", "#E69F00", "^", "--"),
             ("4c", "int4-kvfp8", "INT4 weights + FP8 KV", "#CC79A7", "D", "-.")]
    for sess, v, lab, col, mk, ls in right:
        d = p[(p.session == sess) & (p.variant == v)]
        axs[0, 1].plot(d.C, d.att_standard, marker=mk, ms=4, color=col, ls=ls, label=lab)
        axs[1, 1].plot(d.C, d.itl_p99_ms, marker=mk, ms=4, color=col, ls=ls)
    for ax in axs[0]:
        passline(ax)
        ax.set_ylim(0, 1.04)
    axs[0, 0].set_ylabel("standard-tier\nattainment")
    axs[1, 0].set_ylabel("inter-token\ngap p99 (ms)")
    fig.align_ylabels(axs[:, 0])
    for ax in axs[1]:
        ax.set_yscale("log")
        ax.set_xlabel("requests in flight C (think time 0)")
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 4, 8, 16, 32], ["1", "4", "8", "16", "32"])
    axs[0, 1].set_xlim(3, 40)
    axs[0, 0].set_xlim(0.8, 20)
    axs[0, 0].set_title("(a) session 3: backends, chunk, EAGLE3 (bf16)", loc="left", fontsize=8.5)
    axs[0, 1].set_title("(b) session 4: precision and chunk 256", loc="left", fontsize=8.5)
    from matplotlib.ticker import FixedLocator, NullLocator
    for ax in axs[1]:
        ax.yaxis.set_major_locator(FixedLocator([50, 100, 200, 400, 800]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_yticklabels(["50", "100", "200", "400", "800"])
        ax.set_ylim(35, 1000)
    for top, bottom in ((axs[0, 0], axs[1, 0]), (axs[0, 1], axs[1, 1])):
        bottom.legend(*top.get_legend_handles_labels(), frameon=False, fontsize=6.6, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=1)
    fig.tight_layout()
    save(fig, "fig-ch05-probe.png")


# ------------------------------------------------------------------ 5. FP8 floor
def fig_fp8():
    fl = read("ch05-fp8-floor.csv")
    st = read("ch05-step-time.csv")
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.9))
    ax = axs[0]
    x = np.arange(len(fl))
    w = 0.36
    ax.bar(x - w / 2, fl.paper_tpot_ms, w, color="#BBBBBB", edgecolor="#333333", lw=0.7, label="roofline floor (paper model)")
    ax.bar(x + w / 2, fl.measured_tpot_ms, w, color="#0072B2", edgecolor="#333333", lw=0.7, label="measured, one request alone")
    for i, r in fl.iterrows():
        ax.text(i - w / 2, r.paper_tpot_ms + 0.8, f"{r.paper_tpot_ms:.1f}", ha="center", fontsize=7.5)
        ax.text(i + w / 2, r.measured_tpot_ms + 0.8, f"{r.measured_tpot_ms:.1f}", ha="center", fontsize=7.5)
    ax.axhline(30, color=TIER_COLOR["strict"], lw=1, ls="--")
    ax.text(1.0, 31, "strict TPOT 30 ms", color=TIER_COLOR["strict"], fontsize=7.5, ha="center")
    ax.set_xticks(x, [f"{c}\n({g} GB of weights)" for c, g in zip(fl.config, fl.weights_gb)])
    ax.set_ylabel("time per output token (ms)")
    ax.set_ylim(0, 52)
    ax.set_title("(a) idle decode step", loc="left")
    ax.legend(frameon=False, fontsize=6.8, loc="upper right")
    ax.grid(axis="x", alpha=0)
    ax = axs[1]
    for cfg, col, mk in (("bf16 (triton+pytorch)", "#999999", "o"), ("FP8 + chunk 256", "#0072B2", "s")):
        d = st[st.config == cfg]
        ax.plot(d.running, d.step_ms, marker=mk, ms=4, color=col, label=cfg)
    ax.axhline(50, color=TIER_COLOR["standard"], lw=1, ls="--")
    ax.text(29, 51, "standard TPOT 50 ms", color=TIER_COLOR["standard"], fontsize=7.5, ha="right")
    ax.axhline(30, color=TIER_COLOR["strict"], lw=1, ls="--")
    ax.set_xlabel("requests running in the batch")
    ax.set_ylabel("decode step time (ms)")
    ax.set_title("(b) step time grows with the batch", loc="left")
    ax.set_ylim(0, 70)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    save(fig, "fig-ch05-fp8.png")


# ------------------------------------------------------------------ 7. stall schematic
def fig_stall():
    fig, axs = plt.subplots(3, 1, figsize=(6.8, 3.1), sharex=True)
    DEC, PRE = "#0072B2", "#E69F00"

    def row(ax, title, slices, chunk_note):
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 3.4)
        ax.axis("off")
        ax.text(0, 3.2, title, fontsize=8, fontweight="bold", va="center")
        # row of reader A (y=1.6) and the new prompt P (y=0.5)
        ax.text(-1, 1.65, "reader A\n(decoding)", fontsize=6.8, ha="right", va="center")
        ax.text(-1, 0.5, "new prompt P\n(prefill)", fontsize=6.8, ha="right", va="center")
        t = 0
        # A decodes alone for 14 units, then P arrives
        for k in range(7):
            ax.add_patch(Rectangle((t + k * 2, 1.35), 1.6, 0.6, fc=DEC, ec="#333333", lw=0.4))
        t = 14
        for kind, w in slices:
            if kind == "P":
                ax.add_patch(Rectangle((t, 0.2), w, 0.6, fc=PRE, ec="#333333", lw=0.4, hatch="//"))
            else:
                ax.add_patch(Rectangle((t, 1.35), w, 0.6, fc=DEC, ec="#333333", lw=0.4))
            t += w
        end = t
        for k in range(7):
            ax.add_patch(Rectangle((end + 1 + k * 2, 1.35), 1.6, 0.6, fc=DEC, ec="#333333", lw=0.4))
        ax.text(98, 0.5, chunk_note, fontsize=6.8, ha="right", va="center", style="italic")
        return end

    # (a) one big prefill: A stalls for the whole prefill
    row(axs[0], "(a) default chunk: the whole prompt in one step", [("P", 40)], "A waits one long gap; P\ngets its first token at once")
    axs[0].add_patch(FancyArrowPatch((14, 2.3), (54, 2.3), arrowstyle="<->", mutation_scale=7, lw=0.8, color="#D55E00"))
    axs[0].text(34, 2.55, "gap in A's tokens = whole prefill", fontsize=6.8, ha="center", color="#D55E00")
    # (b) chunk 256: slices interleaved
    sl = []
    for _ in range(5):
        sl += [("P", 7), ("D", 2.2)]
    row(axs[1], "(b) chunk 256: slices interleaved with A's decode steps", sl, "short gaps for A; P waits\nlonger for its first token")
    axs[1].add_patch(FancyArrowPatch((14, 2.3), (21, 2.3), arrowstyle="<->", mutation_scale=7, lw=0.8, color="#D55E00"))
    axs[1].text(17.5, 2.55, "short gap", fontsize=6.8, ha="center", color="#D55E00")
    # (c) mixed chunk: slice and decode share one pass
    sl = [("M", 9.2)] * 5
    ax = axs[2]
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 3.4)
    ax.axis("off")
    ax.text(0, 3.2, "(c) + mixed chunk: slice and A's decode step run in one pass", fontsize=8, fontweight="bold", va="center")
    ax.text(-1, 1.65, "reader A", fontsize=6.8, ha="right", va="center")
    ax.text(-1, 0.5, "new prompt P", fontsize=6.8, ha="right", va="center")
    for k in range(7):
        ax.add_patch(Rectangle((k * 2, 1.35), 1.6, 0.6, fc=DEC, ec="#333333", lw=0.4))
    t = 14
    for _ in range(5):
        ax.add_patch(Rectangle((t, 1.35), 8, 0.6, fc=DEC, ec="#333333", lw=0.4))
        ax.add_patch(Rectangle((t, 0.2), 8, 0.6, fc=PRE, ec="#333333", lw=0.4, hatch="//"))
        t += 9
    for k in range(7):
        ax.add_patch(Rectangle((t + k * 2, 1.35), 1.6, 0.6, fc=DEC, ec="#333333", lw=0.4))
    ax.text(98, 0.5, "weights are read once per pass", fontsize=6.8, ha="right", va="center", style="italic")
    axs[2].text(50, -0.35, "time  ->   (schematic, not to scale; blue = one decode step of A, hatched = prefill work)", fontsize=6.8, ha="center")
    fig.subplots_adjust(left=0.1, right=0.99, top=0.99, bottom=0.04, hspace=0.05)
    save(fig, "fig-ch05-stall.png")


# ------------------------------------------------------------------ 8. chunk size
def fig_chunk():
    v = read("ch05-u450-variants.csv").set_index("label")
    names = ["SGLang default chunk", "SGLang chunk 256", "SGLang chunk 512", "SGLang chunk 1024"]
    xl = ["4,096\n(default)", "256", "512", "1,024"]
    cols = ["#BBBBBB", "#0072B2", "#BBBBBB", "#BBBBBB"]
    fig, axs = plt.subplots(1, 4, figsize=(6.8, 2.5))
    spec = [("standard", "standard-tier\nattainment", 1.0, "{:.3f}"), ("gap_p90_ms", "longest gap per\nrequest, p90 (ms)", None, "{:.0f}"), ("tpot_miss_pct", "requests missing\nTPOT (%)", None, "{:.1f}"), ("ttft_miss_pct", "requests missing\nTTFT (%)", None, "{:.1f}")]
    for ax, (col, ttl, top, fmt) in zip(axs, spec):
        ys = [v.loc[n, col] for n in names]
        ax.bar(range(4), ys, color=cols, edgecolor="#333333", lw=0.7)
        for i, y in enumerate(ys):
            if col == "standard":  # inside the bar, clear of the pass line
                ax.text(i, y - 0.04, fmt.format(y), ha="center", va="top", fontsize=6.4, rotation=90, color="white" if i == 1 else "black")
            else:
                ax.text(i, y * 1.02, fmt.format(y), ha="center", fontsize=7)
        ax.set_xticks(range(4), xl, fontsize=6.6)
        ax.set_title(ttl, fontsize=8)
        ax.grid(axis="x", alpha=0)
        if col == "standard":
            ax.set_ylim(0, 1.0)
            ax.axhline(0.90, color="#333333", lw=0.8, ls=":")
        else:
            ax.set_ylim(0, max(ys) * 1.18)
    axs[0].set_xlabel("")
    fig.text(0.5, 0.0, "chunked-prefill size (tokens), FP8 weights + KV, U = 450, real think time, 10 min", ha="center", fontsize=7.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "fig-ch05-chunk.png")


# ------------------------------------------------------------------ 11. prefill / decode split and TTFT by prompt length
def fig_split():
    sp = read("ch05-split.csv")
    tl = read("ch05-ttft-length.csv")
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 3.3), gridspec_kw=dict(width_ratios=[1.15, 1]))
    ax = axs[0]
    rows = [("bf16 mix, C=1", "chat"), ("bf16 mix, C=1", "rag"), ("bf16 mix, C=1", "code"), ("bf16 mix, C=16", "chat"), ("bf16 mix, C=16", "rag"), ("bf16 mix, C=16", "code")]
    labs, pre, dec = [], [], []
    for s, k in rows:
        r = sp[(sp.series == s) & (sp.klass == k)].iloc[0]
        labs.append(f"{k}, C={s.split('C=')[1]}")
        pre.append(r.ttft_s)
        dec.append(r.decode_s)
    y = np.arange(len(rows))[::-1]
    ax.barh(y, pre, color="#E69F00", edgecolor="#333333", lw=0.6, hatch="//", label="before first token (TTFT, prefill + queue)")
    ax.barh(y, dec, left=pre, color="#0072B2", edgecolor="#333333", lw=0.6, label="after first token (decode)")
    for yi, a, b in zip(y, pre, dec):
        ax.text(a + b + 0.2, yi, f"{100 * a / (a + b):.0f} % before 1st token", va="center", fontsize=7)
    ax.set_yticks(y, labs, fontsize=7.5)
    ax.set_xlabel("mean time per request (s), bf16, think time 0")
    ax.set_xlim(0, 19)
    ax.legend(frameon=False, fontsize=6.6, loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=1)
    ax.set_title("(a) where a request spends its time", loc="left", fontsize=8.5)
    ax.grid(axis="y", alpha=0)
    ax = axs[1]
    order = ["<1k", "1-2k", "2-4k", ">=4k"]
    for eng in ("SGLang", "vLLM"):
        for u in (150, 225):
            d = tl[(tl.engine == eng) & (tl.U == u)].set_index("bucket").loc[order]
            ax.plot(range(4), d.ttft_p50, marker=ENG_MARK[eng], ms=4.5, color=ENG_COLOR[eng], ls="-" if eng == "SGLang" else "--", lw=1.1,
                    mfc=ENG_COLOR[eng] if u == 150 else "white", label=f"{eng}, U={u}")
    ax.set_xticks(range(4), order)
    ax.set_xlabel("prompt tokens")
    ax.set_ylabel("TTFT p50 on an empty server (s)")
    ax.set_title("(b) first token against prompt length", loc="left", fontsize=8.5)
    ax.legend(frameon=False, fontsize=6.8, loc="upper left")
    fig.tight_layout()
    save(fig, "fig-ch05-split.png")


# ------------------------------------------------------------------ 12. engines
def fig_engines():
    slo = read("ch05-slo-rows.csv")
    bc = read("ch05-best-case.csv")
    l4 = slo[slo.gpus == "1xL4"]
    sg = l4[(l4.config == "sglang; fp8, kv fp8, chunk 256, flashinfer, mixed") & (l4.session.isin(["8a", "4e", "12a", "24a"]))].sort_values("U")
    vl = l4[(l4.config == "vllm; fp8, budget 256, linear triton") & (l4.session.isin(["8b", "7b", "12b"]))].sort_values("U")
    tr = l4[l4.config == "trtllm; fp8"].sort_values("U")
    fig, axs = plt.subplots(2, 2, figsize=(6.8, 4.4))
    ax = axs[0, 0]
    for name, d in (("SGLang", sg), ("vLLM", vl), ("TensorRT-LLM", tr)):
        ax.errorbar(d.U, d.standard, yerr=d.standard_sd.fillna(0), marker=ENG_MARK[name], ms=4, color=ENG_COLOR[name], capsize=2, lw=1.1, label=name)
    passline(ax)
    ax.set_xlabel("users U")
    ax.set_ylabel("standard-tier attainment")
    ax.set_ylim(0, 1.04)
    ax.set_title("(a) 1 × L4: SGLang, vLLM, TensorRT-LLM", loc="left", fontsize=8.2)
    ax.legend(frameon=False, fontsize=7)
    ax = axs[0, 1]
    tp = read("ch05-ttft-p90-u.csv")
    for eng in ("SGLang", "vLLM"):
        d = tp[tp.engine == eng]
        ax.plot(d.U, d.ttft_p90_s, marker=ENG_MARK[eng], ms=4, color=ENG_COLOR[eng], ls="-" if eng == "SGLang" else "--", label=eng)
    ax.axhline(1.0, color=TIER_COLOR["standard"], lw=0.8, ls=":")
    ax.set_yscale("log")
    ax.set_xlabel("users U")
    ax.set_yticks([1, 2, 5, 10, 20, 40], ["1", "2", "5", "10", "20", "40"])
    ax.minorticks_off()
    ax.set_ylabel("TTFT p90 (s)")
    ax.set_title("(b) past the knee (note 10)", loc="left", fontsize=8.2)
    ax.legend(frameon=False, fontsize=7)
    ax = axs[1, 0]
    for eng, name in (("sglang", "SGLang"), ("vllm", "vLLM")):
        d = bc[bc.engine == eng]
        ax.plot(d.C, d.agg_tps, marker=ENG_MARK[name], ms=4, color=ENG_COLOR[name], ls="-" if eng == "sglang" else "--", label=name)
    ax.axhline(250, color=GREY, lw=0.8, ls=":")
    ax.text(40, 190, "public claim\n250 tok/s", fontsize=6.8, color="#555555", ha="center", va="top")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 4, 16, 32, 64, 128], ["1", "4", "16", "32", "64", "128"])
    ax.set_yscale("log")
    ax.set_xlabel("requests in flight C (short prompts, no think time)")
    ax.set_ylabel("output tokens per second")
    ax.set_yticks([50, 100, 250, 500, 1000, 2500], ["50", "100", "250", "500", "1,000", "2,500"])
    ax.minorticks_off()
    ax.set_title("(c) best case (note 21)", loc="left", fontsize=8.2)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax = axs[1, 1]
    l40 = slo[(slo.gpus == "1xL40S") & (slo.U < 2700)]  # U = 2700: load generator stalled, invalid (note 14)
    sgl = l40[l40.config == "sglang; fp8, kv fp8, chunk 256, flashinfer, mixed"].sort_values("U")
    vll = l40[l40.config == "vllm; fp8, budget 256, linear triton"].sort_values("U")
    ax.plot(sgl.U, sgl.standard, marker="o", ms=4, color=ENG_COLOR["SGLang"], label="SGLang, L40S")
    ax.plot(vll.U, vll.standard, marker="s", ms=4, color=ENG_COLOR["vLLM"], ls="--", label="vLLM, L40S")
    ax.plot(sg.U, sg.standard, marker="o", ms=3, color=ENG_COLOR["SGLang"], alpha=0.45, lw=0.8, label="SGLang, L4")
    passline(ax)
    ax.set_xlim(0, 2150)
    ax.set_xticks([0, 500, 1000, 1500, 2000], ["0", "500", "1,000", "1,500", "2,000"])
    ax.set_xlabel("users U")
    ax.set_ylabel("standard-tier attainment")
    ax.set_ylim(0, 1.04)
    ax.set_title("(d) one L40S for comparison", loc="left", fontsize=8.2)
    ax.legend(frameon=False, fontsize=7, loc="lower left")
    fig.tight_layout()
    save(fig, "fig-ch05-engines.png")


if __name__ == "__main__":
    import sys

    todo = sys.argv[1:] or ["method", "baseline", "ladder", "probe", "fp8", "stall", "chunk", "split", "engines"]
    for n in todo:
        globals()["fig_" + n]()

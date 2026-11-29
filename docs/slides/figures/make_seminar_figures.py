#!/usr/bin/env python3
"""Draw every figure of the seminar deck (docs/slides/seminar.md) into docs/slides/figures/*.png.

Run from the repo root:   .venv/bin/python docs/slides/figures/make_seminar_figures.py
Outputs (PNG, 11 x 5.5 inch at 200 dpi, large fonts, theme colours):
  fig_kv_growth.png    prefill fills the KV cache at once, decode adds one token per step
  fig_kv_bytes.png     KV bytes per token by model and precision (computed from model configs)
  fig_kv_arch.png      KV bytes per token by architecture (GQA, MLA, hybrid ...), log scale
  fig_paged.png        contiguous allocation versus paged blocks and a block table (illustration)
  fig_radix.png        radix tree of shared prompt prefixes (illustration)
  fig_eviction.png     which tokens StreamingLLM, H2O and SnapKV keep (illustration)
  fig_tiers.png        GPU -> host -> disk -> remote tiers and the frameworks that offer each
  fig_ours_prefix.png  our measurement: prefix cache and 8 GB HiCache, standard SLO share (note 07 sec 4)
  fig_ours_hicache.png our measurement: HiCache 64 GB against radix only (CHANGELOG Step 158, 1 seed)
  fig_sim_host.png     note 20 simulation: prefix hit versus host pool size (1 x L4, U = 520)
  fig_ours_pd.png      our negative result: prefill/decode split on 2 x L4 (notes 16 and 18)
  Wide figures (15 x 5.5 inch) for the picture slides; numbers copied from the slide or note that cites them:
  fig_hybrid.png       Qwen3-Next layer layout; KV that grows against a fixed state (schematic)
  fig_quant.png        FP8 halves the bytes; KIVI per-channel K, per-token V; ours on L40S (FP8 against bf16 KV)
  fig_offload_six.png  headline gains of six offload systems (vendor or paper, not comparable)
  fig_pd_transfer.png  prefill/decode split: 211 MiB of KV per prompt and the link it needs
  fig_routing.png      ours: four routers on 2 x L40S, standard share and prefix hit (1 seed)
  fig_mm_tokens.png    visual tokens per image or video, log scale, with the KV it costs
  fig_mm_reuse.png     multimodal reuse by chained block keys, and visual-token pruning (illustration)
  fig_side_channel.png prefix-cache timing side channel (illustration)
  fig_isolation.png    isolation scope from global to per user, who does what
  fig_frameworks.png   Dynamo over vLLM, SGLang and TensorRT-LLM: reuse, offload, transfer, routing
  fig_open.png         the three open problems (illustration)
  fig_summary.png      the deployment order we would use, and what we did not or could not use
Downloaded paper figures live in figures/web/ (sources: figures/web/SOURCES.md).

Every number is either computed from a model config (formula in docs/GLOSSARY.md) or copied from the repo note named in
the docstring of its function. Diagrams marked "illustration" carry no data.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

OUT = Path(__file__).resolve().parent

RED, BLUE, SAGE, CREAM, INK = "#D73E33", "#3F6F8B", "#5F7535", "#886C39", "#1A1A1A"
GREY = "#595959"
T_RED, T_BLUE, T_SAGE, T_CREAM, T_WARM = "#FFEBEB", "#E7EEF3", "#EEF3E4", "#FAF5E7", "#FBF9F5"
LINE = "#BDBDBD"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 19,
        "axes.labelsize": 20,
        "axes.titlesize": 20,
        "xtick.labelsize": 19,
        "ytick.labelsize": 19,
        "legend.fontsize": 19,
        "axes.edgecolor": GREY,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote", name)


def canvas(w=11, h=5.5, xlim=(0, 110), ylim=(0, 55)):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text="", fc="white", ec=LINE, tc=INK, fs=16, bold=False, lw=1.5, round_=0.6, ha="center"):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={round_}", fc=fc, ec=ec, lw=lw)
    ax.add_patch(p)
    if text:
        tx = x + w / 2 if ha == "center" else x + 1.0
        ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs, color=tc,
                fontweight="bold" if bold else "normal", linespacing=1.25)
    return p


def arrow(ax, x0, y0, x1, y1, color=RED, lw=2.5, style="-|>", ms=18, rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=ms, color=color,
                                 lw=lw, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


# --------------------------------------------------------------------------------------------------------------
def fig_kv_growth():
    """Illustration: a prompt of 8 tokens is prefilled at once, then decode appends one KV entry per step."""
    fig, ax = canvas(h=5.6, xlim=(0, 112), ylim=(0, 56))
    cw, ch, x0, step = 5.2, 5.4, 41, 5.7
    rows = [
        (40, "Prefill", "one pass over the prompt", 8, 0),
        (25, "Decode, step 1", "reads 8 entries, adds 1", 8, 1),
        (10, "Decode, step 4", "reads 11 entries, adds 1", 8, 4),
    ]
    for y, name, sub, n_prompt, n_gen in rows:
        ax.text(0, y + ch / 2 + 1.8, name, fontsize=18, fontweight="bold", va="center")
        ax.text(0, y + ch / 2 - 2.0, sub, fontsize=15, va="center", color=GREY)
        for i in range(n_prompt + n_gen):
            gen = i >= n_prompt
            box(ax, x0 + i * step, y, cw, ch, "K V", fc=T_SAGE if gen else T_BLUE,
                ec=SAGE if gen else BLUE, fs=14, lw=2)
        if n_gen:
            cx = x0 + (n_prompt + n_gen - 1) * step + cw / 2
            arrow(ax, cx, y + ch + 3.6, cx, y + ch + 0.4, color=RED, lw=2.5)
    ax.text(0, 53.5, "one K V entry per token and per layer; the cache only grows while the answer is written",
            fontsize=16, color=INK)
    box(ax, 0, 1.0, 3.6, 3.0, "", fc=T_BLUE, ec=BLUE, lw=2)
    ax.text(5, 2.5, "prompt token", fontsize=16, va="center")
    box(ax, 33, 1.0, 3.6, 3.0, "", fc=T_SAGE, ec=SAGE, lw=2)
    ax.text(38, 2.5, "generated token", fontsize=16, va="center")
    ax.text(72, 2.5, "red arrow: the new token", fontsize=16, va="center", color=RED)
    save(fig, "fig_kv_growth.png")


# --------------------------------------------------------------------------------------------------------------
def kv_bytes(layers, kv_heads, head_dim, elem_bytes):
    """docs/GLOSSARY.md: layers x kv_heads x head_dim x 2 (K and V) x bytes per element."""
    return layers * kv_heads * head_dim * 2 * elem_bytes


def fig_kv_bytes():
    """KiB per token for four dense GQA models, bf16 and FP8 KV.
    Configs: Qwen3-4B-Instruct-2507 36 x 8 x 128 (repo, note 12); Qwen3-30B-A3B 48 x 4 x 128 (note 05 / 12);
    Mistral-7B-v0.1 32 x 8 x 128 and Qwen3-32B 64 x 8 x 128 (Hugging Face config.json, note 41 sec 5.2)."""
    models = [
        ("Qwen3-4B", (36, 8, 128)),
        ("Qwen3-30B-A3B", (48, 4, 128)),
        ("Mistral-7B", (32, 8, 128)),
        ("Qwen3-32B", (64, 8, 128)),
    ]
    bf16 = [kv_bytes(*c, 2) / 1024 for _, c in models]
    fp8 = [kv_bytes(*c, 1) / 1024 for _, c in models]
    fig, ax = plt.subplots(figsize=(11, 5.5))
    xs = range(len(models))
    w = 0.38
    b1 = ax.bar([x - w / 2 for x in xs], bf16, w, color=BLUE, label="bf16 KV (2 bytes)")
    b2 = ax.bar([x + w / 2 for x in xs], fp8, w, color=SAGE, label="FP8 KV (1 byte)")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 4, f"{b.get_height():.0f}", ha="center",
                    fontsize=21, fontweight="bold")
    ax.set_xticks(list(xs))
    ax.set_xticklabels([f"{m}\n{c[0]} layers\n{c[1]} KV heads" for m, c in models], fontsize=18)
    ax.set_ylabel("KiB of KV cache per token")
    ax.set_ylim(0, 300)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", color="#EAEAEA")
    ax.set_axisbelow(True)
    save(fig, "fig_kv_bytes.png")


def fig_kv_arch():
    """Bytes per token (bf16, KiB), log scale. Computed from model configs (note 41 sec 5.2).
    DeepSeek-V3 as MHA: 128 heads x (192 K + 128 V) x 61 layers x 2 B = 4,997,120 B = 4880 KiB (our comparison).
    DeepSeek-V3 MLA: 61 x (512 + 64) x 2 B = 70,272 B = 68.6 KiB.
    Gemma 3 27B: 10 global layers x 16 KV heads x 128 x 2 x 2 B = 80 KiB per token beyond the window (layer split
    62 // 6 = 10, rule read in the HF Gemma3 config class, note 41 section 9). Qwen3-Next-80B-A3B: 12 full-attention layers, 2 KV heads, head_dim 256 = 24 KiB."""
    rows = [
        ("DeepSeek-V3 if cached as MHA\n(hypothetical)", 4997120 / 1024, "hyp"),
        ("Qwen3-32B  (GQA)", kv_bytes(64, 8, 128, 2) / 1024, "gqa"),
        ("Mistral-7B  (GQA, window 4096)", kv_bytes(32, 8, 128, 2) / 1024, "gqa"),
        ("Gemma 3 27B  (5 local : 1 global)\nper token beyond the window*", kv_bytes(10, 16, 128, 2) / 1024, "swa"),
        ("DeepSeek-V3  (MLA)", 61 * (512 + 64) * 2 / 1024, "mla"),
        ("Qwen3-Next-80B  (1 attention : 3 linear)\n+ fixed state per sequence", kv_bytes(12, 2, 256, 2) / 1024, "hyb"),
    ]
    rows = rows[::-1]
    col = {"hyp": "white", "gqa": BLUE, "swa": CREAM, "mla": RED, "hyb": SAGE}
    fig, ax = plt.subplots(figsize=(11, 5.8))
    for i, (name, val, kind) in enumerate(rows):
        ax.barh(i, val, color=col[kind], edgecolor=GREY if kind == "hyp" else col[kind], hatch="//" if kind == "hyp" else None,
                linewidth=1.5, height=0.62)
        ax.text(val * 1.12, i, f"{val:,.1f} KiB" if val < 1000 else f"{val:,.0f} KiB", va="center", fontsize=20,
                fontweight="bold")
    ax.set_xscale("log")
    ax.set_xlim(10, 20000)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=17)
    ax.set_xlabel("KiB of KV cache per token, bf16 (log scale)")
    ax.grid(axis="x", color="#EAEAEA")
    ax.set_axisbelow(True)
    save(fig, "fig_kv_arch.png")


# --------------------------------------------------------------------------------------------------------------
def fig_paged():
    """Illustration (no data): contiguous slabs waste memory; fixed blocks plus a block table do not."""
    fig, ax = canvas(h=6.2, ylim=(0, 62))
    ax.text(0, 59, "Before: one contiguous slab per request, sized for the longest answer", fontsize=17,
            fontweight="bold", va="center")
    cell, gap = 3.2, 0.4
    layout = [("A", 6, 3), ("B", 4, 4), ("C", 7, 2)]  # name, cells in use, reserved but unused
    x = 0.5
    for name, used, wasted in layout:
        x_start = x
        for i in range(used + wasted):
            u = i < used
            box(ax, x, 46, cell, 6, "", fc=T_BLUE if u else T_RED, ec=BLUE if u else RED, lw=1.5, round_=0.3)
            x += cell + gap
        ax.text((x_start + x - gap) / 2, 54.2, f"request {name}", ha="center", fontsize=15, color=GREY)
        x += 3.0
    box(ax, 0.5, 38.0, 3.2, 4.2, "", fc=T_BLUE, ec=BLUE, lw=1.5, round_=0.3)
    ax.text(5, 40.1, "tokens in use", fontsize=16, va="center")
    box(ax, 30, 38.0, 3.2, 4.2, "", fc=T_RED, ec=RED, lw=1.5, round_=0.3)
    ax.text(34.5, 40.1, "reserved, never used", fontsize=16, va="center", color=RED)
    ax.text(66, 40.1, "gaps between slabs are lost too", fontsize=16, va="center", color=RED)
    ax.plot([0, 110], [34.5, 34.5], color=LINE, lw=1)
    ax.text(0, 31, "After: fixed-size blocks anywhere in the pool, a block table per request", fontsize=17,
            fontweight="bold", va="center")
    pool = ["A", "B", "A", "C", "free", "B", "A", "free", "C", "A", "free", "free"]
    cs = {"A": (T_BLUE, BLUE), "B": (T_SAGE, SAGE), "C": (T_CREAM, CREAM), "free": ("white", LINE)}
    px, bw, bg = 38, 5.0, 0.5
    centers = {}
    for i, o in enumerate(pool):
        fc, ec = cs[o]
        box(ax, px + i * (bw + bg), 8, bw, 8, str(i), fc=fc, ec=ec, lw=2, round_=0.3, fs=15)
        centers[i] = px + i * (bw + bg) + bw / 2
    ax.text(px, 4.8, "GPU block pool: blue = request A, green = B, brown = C, white = free", fontsize=15, color=GREY)
    ax.text(0, 24.5, "block table of A", fontsize=17, color=BLUE, fontweight="bold", va="center")
    ax.text(0, 20.8, "logical -> physical", fontsize=15, color=GREY, va="center")
    a_blocks = [i for i, o in enumerate(pool) if o == "A"]
    for r, phys in enumerate(a_blocks):
        bx = 38 + r * 12.6
        box(ax, bx, 21, 11.4, 6, f"{r} -> {phys}", fc=T_BLUE, ec=BLUE, fs=16, lw=2, round_=0.3)
        arrow(ax, bx + 5.7, 21, centers[phys], 16.3, color=BLUE, lw=1.8, ms=14)
    ax.text(0, 0.6, "a request grows one block at a time; a block holds tokens of one request only",
            fontsize=15, color=GREY, va="center")
    save(fig, "fig_paged.png")


# --------------------------------------------------------------------------------------------------------------
def fig_radix():
    """Illustration (no data): a radix tree stores the KV of prompts once per shared prefix."""
    fig, ax = canvas(h=5.8, ylim=(0, 58))
    box(ax, 0.5, 26, 11, 7, "root", fc="white", ec=GREY, fs=17, bold=True)
    sys_ = (17, 26, 26, 7)
    box(ax, *sys_, "system prompt", fc=T_BLUE, ec=BLUE, fs=17)
    arrow(ax, 11.5, 29.5, 17, 29.5, color=GREY, lw=2)
    docx, docy, hist = (52, 39, 25, 7), (52, 26, 25, 7), (52, 12, 25, 7)
    box(ax, *docx, "document X", fc=T_SAGE, ec=SAGE, fs=17)
    box(ax, *docy, "document Y", fc=T_SAGE, ec=SAGE, fs=17)
    box(ax, *hist, "chat of user 1", fc=T_CREAM, ec=CREAM, fs=17)
    arrow(ax, 43, 31.5, 52, 41.5, color=GREY, lw=2)
    arrow(ax, 43, 29.5, 52, 29.5, color=GREY, lw=2)
    arrow(ax, 43, 27.5, 52, 16.5, color=GREY, lw=2)
    q2 = (84, 38, 25, 6)
    leaves = [
        ((84, 46.5, 25, 6), "question 1"),
        (q2, "question 2"),
        ((84, 26.5, 25, 6), "question 3"),
        ((84, 14.5, 25, 6), "turn 2 of user 1"),
    ]
    arrow(ax, 77, 44, 84, 49, color=GREY, lw=2)
    arrow(ax, 77, 42, 84, 41, color=GREY, lw=2)
    arrow(ax, 77, 29.5, 84, 29.5, color=GREY, lw=2)
    arrow(ax, 77, 15.5, 84, 17.5, color=GREY, lw=2)
    for (x, y, w, h), t in leaves:
        box(ax, x, y, w, h, t, fc=T_RED, ec=RED, fs=16)
    for (x, y, w, h) in (sys_, docx, q2):
        ax.add_patch(Rectangle((x - 0.6, y - 0.6), w + 1.2, h + 1.2, fill=False, ec=RED, lw=3, ls="--"))
    ax.text(0.5, 8, "new request: system prompt + document X + question 2", fontsize=17, fontweight="bold")
    ax.text(0.5, 3.0, "dashed red = its path: the first two nodes are hits, only the last one is prefilled", fontsize=16, color=GREY)
    save(fig, "fig_radix.png")


# --------------------------------------------------------------------------------------------------------------
def fig_eviction():
    """Illustration (no data): which of 24 prompt tokens each method keeps. Positions are schematic."""
    fig, ax = canvas(h=5.6, xlim=(0, 112), ylim=(0, 56))
    n, cw, x0, st = 24, 2.95, 34, 3.2
    rows = [
        (43, "StreamingLLM", {0, 1, 2, 3} | set(range(18, 24)), "first tokens (sinks) + newest window", BLUE),
        (28, "H2O", {2, 5, 9, 14} | set(range(19, 24)), "tokens with the most attention + newest", SAGE),
        (13, "SnapKV", {1, 4, 5, 8, 9, 12, 13, 16} | set(range(20, 24)), "chosen once, from the last tokens of the prompt", CREAM),
    ]
    for y, name, keep, note, col in rows:
        ax.text(0, y + 3.2, name, fontsize=18, fontweight="bold", va="center")
        ax.text(x0, y + 8.6, note, fontsize=15, color=GREY, va="center")
        for i in range(n):
            k = i in keep
            box(ax, x0 + i * st, y, cw, 6.4, "", fc=col if k else "white", ec=col if k else LINE, lw=1.5, round_=0.3)
    ax.text(0, 2.6, "colour = kept in the cache, white = dropped (24 prompt tokens, oldest on the left)", fontsize=15, color=GREY)
    save(fig, "fig_eviction.png")


# --------------------------------------------------------------------------------------------------------------
def fig_tiers():
    """Tiers GPU -> host -> disk -> remote and what each framework offers (note 41; research files, UNVERIFIED marks
    stay on the slide). Names only, no numbers."""
    fig, ax = canvas(h=6.4, ylim=(-4, 60))
    tiers = [
        ("GPU memory", "fastest, smallest", T_BLUE, BLUE,
         "vLLM paged blocks + prefix cache\nSGLang radix tree  |  TensorRT-LLM paged blocks\nDynamo KVBM G1"),
        ("Host memory", "pinned RAM, PCIe", T_SAGE, SAGE,
         "vLLM OffloadingConnector  |  SGLang HiCache L2\nTensorRT-LLM host_cache_size\nDynamo KVBM G2  |  LMCache"),
        ("Local disk", "NVMe or shared FS", T_CREAM, CREAM,
         "Dynamo KVBM G3  |  LMCache local disk\nSGLang HiCache file backend\nvLLM tiering spec (fs)"),
        ("Remote store", "over the network", T_RED, RED,
         "Mooncake Store  |  LMCache (Redis, S3)\nSGLang HiCache L3 (Mooncake, 3FS, NIXL)\nDynamo KVBM G4 object store"),
    ]
    h, gap = 12.5, 3.0
    for i, (name, sub, fc, ec, fw) in enumerate(tiers):
        y = 47.5 - i * (h + gap)
        box(ax, 0.5, y, 30, h, "", fc=fc, ec=ec, lw=2.5)
        ax.text(15.5, y + h - 3.6, name, ha="center", fontsize=19, fontweight="bold", color=ec)
        ax.text(15.5, y + 3.0, sub, ha="center", fontsize=15, color=GREY)
        box(ax, 33, y, 76, h, "", fc="white", ec=ec, lw=1.5)
        ax.text(35, y + h / 2, fw, ha="left", va="center", fontsize=15, linespacing=1.55)
        if i < 3:
            arrow(ax, 10, y - 0.2, 10, y - gap + 0.2, color=RED, lw=3)
            arrow(ax, 21, y - gap + 0.2, 21, y - 0.2, color=GREY, lw=2.5)
    ax.text(0.5, -2.5, "red arrows: evicted blocks move down   |   grey arrows: a hit loads them back up", fontsize=16)
    save(fig, "fig_tiers.png")


# --------------------------------------------------------------------------------------------------------------
def bars(ax, labels, series, colors, ylim, fmt="{:.2f}", fs=19, width=0.36):
    n = len(series)
    xs = range(len(labels))
    handles = []
    for k, (name, vals) in enumerate(series):
        off = (k - (n - 1) / 2) * width
        bs = ax.bar([x + off for x in xs], vals, width, color=colors[k], label=name)
        handles.append(bs)
        for b, v in zip(bs, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + ylim[1] * 0.015, fmt.format(v), ha="center",
                    fontsize=fs, fontweight="bold")
    ax.set_xticks(list(xs))
    ax.set_xticklabels(labels)
    ax.set_ylim(*ylim)
    ax.grid(axis="y", color="#EAEAEA")
    ax.set_axisbelow(True)


def fig_ours_prefix():
    """Note 07 sec 4: U = 498, real think time, 10 min each, 826 requests, one seed.
    Standard SLO share: radix off 0.69, radix on 0.78, HiCache + 8 GB host 0.78. Prefix hit 14.9 % (on), 14.6 % (HiCache)."""
    fig, ax = plt.subplots(figsize=(11, 5.5))
    labels = ["radix cache off", "radix cache on", "HiCache, 8 GB host"]
    vals = [0.69, 0.78, 0.78]
    b = ax.bar(labels, vals, 0.55, color=[GREY, BLUE, SAGE])
    for r, v, h in zip(b, vals, ["", "prefix hit\n14.9 %", "prefix hit\n14.6 %"]):
        ax.text(r.get_x() + r.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=20, fontweight="bold")
        ax.text(r.get_x() + r.get_width() / 2, 0.04, h, ha="center", fontsize=17, color="white", fontweight="bold")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("share of requests within\nthe standard latency target")
    ax.grid(axis="y", color="#EAEAEA")
    ax.set_axisbelow(True)
    ax.text(0.99, 0.97, "1 x L4, 498 users, 1 seed", transform=ax.transAxes, ha="right", va="top", fontsize=18, color=GREY)
    save(fig, "fig_ours_prefix.png")


def fig_ours_hicache():
    """CHANGELOG Step 158 (PR #209), run 20261023-1225: 1 x L4, 1 seed, no error bars.
    prefix hit 23.1 -> 34.6 % at U = 260 and 16.0 -> 29.2 % at U = 520; standard share 0.914 -> 0.927 and 0.582 -> 0.770."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 5.5), gridspec_kw={"wspace": 0.32})
    labels = ["260 users", "520 users"]
    bars(a1, labels, [("radix only", [23.1, 16.0]), ("HiCache 64 GB", [34.6, 29.2])], [BLUE, SAGE], (0, 60), fmt="{:.1f}", fs=20)
    a1.set_ylabel("prefix hit, % of prompt tokens")
    a1.legend(frameon=False, loc="upper right", fontsize=18)
    bars(a2, labels, [("radix only", [0.914, 0.582]), ("HiCache 64 GB", [0.927, 0.770])], [BLUE, SAGE], (0, 1.2), fmt="{:.2f}", fs=17, width=0.42)
    a2.set_ylabel("share within the standard target")
    a2.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    save(fig, "fig_ours_hicache.png")


def fig_sim_host():
    """Note 20 sec 3a (simulation, mean of 3 seeds, 1 x L4, U = 520, page 16, write-through): hit share of prompt tokens.
    GPU pool only 21.6, +16 GB 22.7, +32 GB 32.0, +64 GB 40.5, +128 GB 47.3. GPU pool = 199,770 tokens = about 14 GB at
    72 KiB per token; 8 GB = 108k tokens."""
    fig, ax = plt.subplots(figsize=(11, 5.5))
    gpu_pool_tokens, bytes_per_token = 199770, 73728  # 72 KiB per token (FP8 KV), note 20
    ratios = [gb * 1e9 / bytes_per_token / gpu_pool_tokens for gb in (16, 32, 64, 128)]
    labels = ["GPU pool\nonly (1x)"] + [f"+{gb} GB\n{r:.1f}x pool" for gb, r in zip((16, 32, 64, 128), ratios)]
    vals = [21.6, 22.7, 32.0, 40.5, 47.3]
    cols = [GREY, BLUE, BLUE, SAGE, SAGE]
    b = ax.bar(labels, vals, 0.6, color=cols)
    for r, v in zip(b, vals):
        ax.text(r.get_x() + r.get_width() / 2, v + 1, f"{v:.1f}", ha="center", fontsize=22, fontweight="bold")
    ax.set_ylim(0, 58)
    ax.set_ylabel("prefix hit, % of prompt tokens")
    ax.grid(axis="y", color="#EAEAEA")
    ax.set_axisbelow(True)
    ax.text(0.01, 0.97, "simulation, 1 x L4, 520 users, mean of 3 seeds", transform=ax.transAxes, ha="left", va="top", fontsize=18, color=GREY)
    save(fig, "fig_sim_host.png")


def fig_ours_pd():
    """Notes 16 and 18 sec 7: standard share at U = 400 / 520, 1 seed. Prefill/decode split on 2 x L4 over PCIe:
    0.569 / 0.243. Length-aware replicas (15c): 0.916 / 0.951. KV transfer only about 0.03 s (router first_s - prefill_s)."""
    fig, ax = plt.subplots(figsize=(11, 5.5))
    bars(ax, ["400 users", "520 users"], [("prefill/decode split, 2 x L4", [0.569, 0.243]),
                                          ("two replicas, length-aware routing", [0.916, 0.951])], [RED, BLUE], (0, 1.5), fmt="{:.3f}", fs=21, width=0.34)
    ax.set_ylabel("share within the standard target")
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.legend(frameon=False, loc="upper center", fontsize=18, ncol=1, title="2 x L4, 1 seed", title_fontsize=18)
    save(fig, "fig_ours_pd.png")


# --------------------------------------------------------------------------------------------------------------
# Wide figures (15 x 5.5 inch) for the "one picture + one takeaway" slides. Every number is copied from the slide or
# its speaker note in seminar.md, which carry the source; diagrams marked "illustration" carry no data.
def wide(h=5.5, w=15):
    """A canvas whose axes fill the figure: 10 data units per inch on both axes."""
    fig, ax = canvas(w=w, h=h, xlim=(0, w * 10), ylim=(0, h * 10))
    ax.set_position([0, 0, 1, 1])
    return fig, ax


def fig_hybrid():
    """Qwen3-Next-80B-A3B layout (48 layers, full attention every 4th layer, config) and what each layer keeps:
    24 KiB per token for the 12 attention layers, a fixed state of about 38 MB per sequence (bf16, dtype UNVERIFIED).
    Curves are schematic, not to scale."""
    fig, ax = wide()
    ax.text(0, 52, "Qwen3-Next-80B-A3B: 48 layers, one full-attention layer in every four", fontsize=20,
            fontweight="bold", va="center")
    step, cw = 3.1, 2.75
    for i in range(48):
        att = i % 4 == 3
        box(ax, i * step, 40, cw, 7, "", fc=BLUE if att else T_SAGE, ec=BLUE if att else SAGE, lw=1.5, round_=0.3)
    box(ax, 0, 33, 3, 3.6, "", fc=BLUE, ec=BLUE, round_=0.3)
    ax.text(4.2, 34.8, "full attention, 12 layers: a KV cache", fontsize=18, va="center")
    box(ax, 78, 33, 3, 3.6, "", fc=T_SAGE, ec=SAGE, round_=0.3)
    ax.text(82.2, 34.8, "Gated DeltaNet, 36 layers: a fixed state", fontsize=18, va="center")
    # schematic memory against context length
    x0, y0, x1, y1 = 10, 3, 146, 28
    arrow(ax, x0, y0, x1, y0, color=GREY, lw=2)
    arrow(ax, x0, y0, x0, y1, color=GREY, lw=2)
    ax.text(x1, y0 - 2.2, "tokens in the conversation", ha="right", va="center", fontsize=17, color=GREY)
    ax.text(x0 - 1.5, (y0 + y1) / 2, "memory", rotation=90, ha="right", va="center", fontsize=17, color=GREY)
    ax.plot([x0, x1 - 6], [y0 + 0.5, y1 - 2], color=BLUE, lw=4)
    ax.text(14, 24, "attention layers: KV grows, 24 KiB per token\n(computed from config)", fontsize=18,
            color=BLUE, ha="left", va="center", fontweight="bold")
    ax.plot([x0, x1 - 6], [10, 10], color=SAGE, lw=4)
    ax.text(x1 - 6, 6.6, "linear layers: fixed state, about 38 MB per sequence\nin bf16 (computed; dtype UNVERIFIED)",
            fontsize=17, color=SAGE, ha="right", va="center", fontweight="bold")
    ax.text(x1, y1, "schematic, not to scale", ha="right", va="center", fontsize=16, color=GREY)
    save(fig, "fig_hybrid.png")


def fig_quant():
    """FP8 halves the KV of Qwen3-4B (144 -> 72 KiB per token, computed). KIVI idea (illustration): K quantised per
    channel, V per token. Ours, 1 x L40S, FP8 weights, 1 seed (CHANGELOG, L40S box): standard share FP8 KV 0.958 / 0.899
    against bf16 KV 0.945 / 0.803 at 1,350 / 1,700 users; pools 521k and 261k tokens."""
    fig = plt.figure(figsize=(15, 5.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.9, 1.15, 1.25], wspace=0.42)
    a = fig.add_subplot(gs[0])
    vals = [144, 72]
    bs = a.bar(["bf16 KV", "FP8 KV"], vals, 0.6, color=[BLUE, SAGE])
    for b, v in zip(bs, vals):
        a.text(b.get_x() + b.get_width() / 2, v + 4, f"{v} KiB", ha="center", fontsize=21, fontweight="bold")
    a.set_ylim(0, 175)
    a.set_yticks([])
    a.spines["left"].set_visible(False)
    titles = [(a, "1. FP8 halves the bytes\nQwen3-4B, per token")]

    k = fig.add_subplot(gs[1])
    k.set_xlim(-3, 30)
    k.set_ylim(-3, 30)
    k.axis("off")
    titles.append((k, "2. KIVI, 2-bit, no tuning:\nK per channel, V per token"))
    rows, cols, c = 7, 5, 2.1
    for gx, name, mode in ((0, "Keys", "col"), (16, "Values", "row")):
        for r in range(rows):
            for q in range(cols):
                hi = (mode == "col" and q == 2) or (mode == "row" and r == 3)
                k.add_patch(Rectangle((gx + q * c, 4 + r * c * 1.0 + 6), c * 0.92, c * 0.92,
                                      fc=(BLUE if mode == "col" else SAGE) if hi else "white", ec=LINE, lw=1.2))
        k.text(gx + cols * c / 2, 6.6, name, ha="center", fontsize=18, fontweight="bold")
        k.text(gx + cols * c / 2, 2.8, "one scale\nper channel" if mode == "col" else "one scale\nper token",
               ha="center", va="top", fontsize=16, color=GREY)
    k.text(-1.2, 10 + rows * c / 2, "tokens", rotation=90, ha="right", va="center", fontsize=15, color=GREY)

    o = fig.add_subplot(gs[2])
    bars(o, ["1,350 users", "1,700 users"], [("FP8 KV, pool 521k tokens", [0.958, 0.899]),
                                             ("bf16 KV, pool 261k tokens", [0.945, 0.803])],
         [SAGE, BLUE], (0, 1.45), fmt="{:.3f}", fs=15, width=0.42)
    o.set_yticks([0, 0.5, 1.0])
    o.set_ylabel("standard share")
    o.legend(frameon=False, loc="upper center", fontsize=16, ncol=1)
    titles.append((o, "3. Ours: 1 x L40S,\nFP8 weights, 1 seed"))
    for axis, t in titles:
        fig.text(axis.get_position().x0, 0.97, t, fontsize=18, fontweight="bold", va="bottom")
    save(fig, "fig_quant.png")


def fig_offload_six():
    """Headline gains of six offload systems, copied from the slide 'Offload in six systems' (vendor blogs, docs,
    papers; see its speaker note). Not comparable: different metric, model, GPU and workload."""
    fig, ax = wide(h=5.6)
    cards = [
        ("vLLM OffloadingConnector", "TTFT 2x to 22x lower", "blog: H100, Llama-3.1-8B,\nGPU prefix cache off", BLUE, T_BLUE),
        ("SGLang HiCache", "up to 6x throughput", "blog: up to 80 % lower TTFT,\n8-GPU H20 and H800 boxes", SAGE, T_SAGE),
        ("TensorRT-LLM", "up to 14x faster TTFT", "blog: H100 over PCIe vs recompute,\nLlama 3 70B, multi-turn", CREAM, T_CREAM),
        ("Dynamo KVBM", "TTFT 2.2x to 12x", "docs: vs vLLM GPU prefix cache,\nQwen3-8B, H100", BLUE, T_BLUE),
        ("LMCache", "TTFT 2.2x to 3.3x lower", "CacheBlend paper; CacheGen:\nKV 3.5x to 4.3x smaller", SAGE, T_SAGE),
        ("Mooncake", "75 % more requests", "Kimi, under SLO;\nup to 525 % in simulation", CREAM, T_CREAM),
    ]
    w, h, gx, gy = 48, 24.5, 3, 3
    for i, (name, big, sub, ec, fc) in enumerate(cards):
        x = (i % 3) * (w + gx)
        y = 29 if i < 3 else 1.5
        box(ax, x, y, w, h, "", fc=fc, ec=ec, lw=2.5)
        ax.text(x + 2, y + h - 3.6, name, fontsize=19, fontweight="bold", color=ec, va="center")
        ax.text(x + 2, y + h - 10.5, big, fontsize=24, fontweight="bold", color=INK, va="center")
        ax.text(x + 2, y + 5.6, sub, fontsize=16, color=GREY, va="center", linespacing=1.3)
    save(fig, "fig_offload_six.png")


def fig_pd_transfer():
    """Prefill/decode split: the KV of each prompt moves between GPUs. 211 MiB = 3,000 tokens x 72 KiB (Qwen3-4B, FP8
    KV, computed). Link facts copied from the slide: Mooncake README (87 GB/s on 4 x 200G RoCE), Dynamo docs (98 s over
    TCP against 200 to 500 ms, model and hardware not given)."""
    fig, ax = wide()
    box(ax, 0, 22, 34, 26, "", fc=T_BLUE, ec=BLUE, lw=2.5)
    ax.text(17, 41, "Prefill GPU", ha="center", fontsize=22, fontweight="bold", color=BLUE)
    ax.text(17, 31, "reads the whole prompt\nat once, builds its KV", ha="center", va="center", fontsize=17)
    box(ax, 116, 22, 34, 26, "", fc=T_SAGE, ec=SAGE, lw=2.5)
    ax.text(133, 41, "Decode GPU", ha="center", fontsize=22, fontweight="bold", color=SAGE)
    ax.text(133, 31, "writes the answer,\none token per step", ha="center", va="center", fontsize=17)
    ax.add_patch(FancyArrowPatch((36, 35), (114, 35), arrowstyle="simple,head_width=2.2,head_length=1.6,tail_width=1.0",
                                 mutation_scale=18, color=RED))
    ax.text(75, 45.5, "211 MiB", ha="center", fontsize=34, fontweight="bold", color=RED)
    ax.text(75, 28.5, "FP8 KV of one 3,000-token prompt of Qwen3-4B\n(computed: 3,000 x 72 KiB), for every request",
            ha="center", va="center", fontsize=17)
    box(ax, 0, 9, 150, 9, "", fc="white", ec=SAGE, lw=2)
    ax.text(2, 13.5, "fast link (RDMA)", fontsize=18, fontweight="bold", color=SAGE, va="center")
    ax.text(34, 13.5, "NIXL, Mooncake Transfer Engine: up to 87 GB/s on 4 x 200G RoCE (Mooncake README)",
            fontsize=17, va="center")
    box(ax, 0, -1, 150, 9, "", fc="white", ec=RED, lw=2)
    ax.text(2, 3.5, "slow link (TCP)", fontsize=18, fontweight="bold", color=RED, va="center")
    ax.text(34, 3.5, "Dynamo docs: about 98 s TTFT, against 200 to 500 ms (model and hardware not given)",
            fontsize=17, va="center")
    ax.set_ylim(-2, 55)
    save(fig, "fig_pd_transfer.png")


def fig_routing():
    """Ours (CHANGELOG, L40S box): 2 x L40S, 2 SGLang replicas, the same request stream for four routers, U = 3,223,
    1 seed. Standard share: cache-aware 0.948, length 0.925, round robin 0.920, sticky 0.910. Prefix hit: round robin
    6.5 %, sticky 11.9 %, cache-aware 11.6 % (length: not on the slide, so not drawn)."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.3})
    names = ["SGLang\ncache-aware", "by prompt\nlength", "round\nrobin", "sticky"]
    cols = {"SGLang\ncache-aware": SAGE, "by prompt\nlength": CREAM, "round\nrobin": GREY, "sticky": BLUE}
    share = [0.948, 0.925, 0.920, 0.910]
    bs = a.bar(names, share, 0.6, color=[cols[n] for n in names])
    for r, v in zip(bs, share):
        a.text(r.get_x() + r.get_width() / 2, v + 0.003, f"{v:.3f}", ha="center", fontsize=21, fontweight="bold")
    a.set_ylim(0.85, 0.97)
    a.set_yticks([0.85, 0.90, 0.95])
    a.set_ylabel("standard share (axis from 0.85)")
    a.set_title("Share within the standard target", fontsize=20, fontweight="bold", loc="left")
    hn = ["SGLang\ncache-aware", "round\nrobin", "sticky"]
    hit = [11.6, 6.5, 11.9]
    hb = b.bar(hn, hit, 0.6, color=[cols[n] for n in hn])
    for r, v in zip(hb, hit):
        b.text(r.get_x() + r.get_width() / 2, v + 0.3, f"{v:.1f} %", ha="center", fontsize=21, fontweight="bold")
    b.set_ylim(0, 15)
    b.set_ylabel("prefix hit, % of prompt tokens")
    b.set_title("Prefix hit", fontsize=20, fontweight="bold", loc="left")
    for x in (a, b):
        x.grid(axis="y", color="#EAEAEA")
        x.set_axisbelow(True)
        x.tick_params(axis="x", labelsize=18)
    fig.text(0.99, 0.99, "2 x L40S, 2 SGLang replicas, 3,223 users, 1 seed", ha="right", va="top", fontsize=17, color=GREY)
    save(fig, "fig_routing.png")


def fig_mm_tokens():
    """Visual tokens per image or video, log scale, copied from the slide 'Multimodal KV: the size of the problem':
    Gemma 3 256 per image; LLaVA-1.5 576; Qwen3-VL 1024 x 1024 image about 1,024 (32 x 32 px per token, computed);
    Qwen2.5-VL 4 to 16,384 per image; Qwen3-VL video under 224K tokens. KV: Qwen3-VL-8B 144 KiB per token, so about
    144 MiB per image and about 31 GiB at the 224K cap (computed)."""
    rows = [
        ("Gemma 3\nfixed, any image", 256, None, "256", BLUE),
        ("LLaVA-1.5\n336 px encoder, 24 x 24 grid", 576, None, "576", BLUE),
        ("Qwen3-VL, 1024 x 1024 image\n32 x 32 px per token", 1024, None, "about 1,024  =  about 144 MiB of KV", SAGE),
        ("Qwen2.5-VL, one image\n28 x 28 px per token", 16384, 4, "4 to 16,384, set by min and max pixels", CREAM),
        ("Qwen3-VL, video\n2 fps, up to 2,048 frames", 224000, None, "under 224K  =  about 31 GiB of KV", RED),
    ][::-1]
    fig, ax = plt.subplots(figsize=(15, 5.5))
    for i, (name, hi, lo, lab, c) in enumerate(rows):
        if lo:
            ax.barh(i, hi - lo, left=lo, color=c, height=0.6, alpha=0.9)
        else:
            ax.barh(i, hi, left=1, color=c, height=0.6)
        ax.text(hi * 1.25, i, lab, va="center", fontsize=19, fontweight="bold")
    ax.set_xscale("log")
    ax.set_xlim(1, 3e8)
    ax.set_xticks([1, 10, 100, 1000, 10000, 100000])
    ax.set_xticklabels(["1", "10", "100", "1,000", "10,000", "100,000"])
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=17)
    ax.set_xlabel("visual tokens per image or video (log scale)")
    ax.grid(axis="x", color="#EAEAEA")
    ax.set_axisbelow(True)
    ax.set_title("KV: Qwen3-VL-8B, 144 KiB per token, the same as a text token (computed)", loc="right",
                 fontsize=17, color=GREY)
    save(fig, "fig_mm_tokens.png")


def fig_mm_reuse():
    """Illustration (no data). Reuse: vLLM puts the image hash into the key of every block that covers the image, and
    each key chains the parent key, so one edited early token breaks every later block, image included. Shrink: keep
    fewer visual tokens (VisionZip 64 of 576 inside the encoder; FastV prunes after layer 2)."""
    fig, ax = wide(h=5.6)
    ax.text(0, 53, "Reuse: vLLM chains block keys", fontsize=19, fontweight="bold", va="center")
    ax.text(0, 48, "key = parent key + block tokens + image hash", fontsize=16, color=GREY, va="center")
    kinds = ["text", "text", "image", "image", "image", "text"]
    bw, st, x0 = 9.4, 10.2, 27
    rows = [
        (35, "request 1", ["new"] * 6),
        (22.5, "same prefix,\nsame image", ["hit"] * 5 + ["new"]),
        (10, "one early token\nedited", ["hit", "edit", "miss", "miss", "miss", "miss"]),
    ]
    for y, name, st_ in rows:
        ax.text(0, y + 3.5, name, fontsize=17, va="center", fontweight="bold")
        for i, (kd, s) in enumerate(zip(kinds, st_)):
            fc = T_CREAM if kd == "image" else T_BLUE
            ec = CREAM if kd == "image" else BLUE
            if s in ("edit", "miss"):
                ec = RED
            lab = {"new": kd, "hit": "hit", "edit": "edited", "miss": "miss"}[s]
            box(ax, x0 + i * st, y, bw, 7, lab, fc=T_RED if s in ("edit", "miss") else fc, ec=ec, lw=2.5 if s != "new" else 1.5,
                fs=16, tc=RED if s in ("edit", "miss") else INK)
            if i:
                arrow(ax, x0 + i * st - 0.9, y + 3.5, x0 + i * st, y + 3.5, color=GREY, lw=1.5, ms=10)
    ax.text(0, 2.5, "image blocks (brown) hit only for the same image at the same position", fontsize=16, color=GREY)
    ax.plot([92, 92], [0, 50], color=LINE, lw=1.5)
    ax.text(96, 53, "Shrink: keep fewer visual tokens", fontsize=19, fontweight="bold", va="center")
    n, c = 12, 3.6
    kept = {(1, 2), (3, 7), (5, 4), (6, 9), (8, 1), (9, 6), (10, 10), (4, 0)}
    for r in range(8):
        for q in range(n):
            k = (r, q) in kept
            ax.add_patch(Rectangle((99 + q * c, 14 + r * c), c * 0.88, c * 0.88, fc=CREAM if k else T_CREAM,
                                   ec=CREAM if k else LINE, lw=1))
    ax.text(121, 10.5, "VisionZip: 64 of 576 tokens kept,\ninside the vision encoder", ha="center", va="top",
            fontsize=16)
    ax.text(121, 47.5, "FastV: full KV in layers 0 to 2,\npruned after layer 2", ha="center", va="center", fontsize=16)
    save(fig, "fig_mm_reuse.png")


def fig_side_channel():
    """Illustration (no data): a prefix-cache hit returns the first token sooner, so a co-tenant who times its own
    probes learns whether someone else sent that prefix."""
    fig, ax = wide()
    box(ax, 0, 36, 26, 12, "victim", fc=T_BLUE, ec=BLUE, fs=21, bold=True)
    box(ax, 0, 5, 26, 12, "attacker", fc=T_RED, ec=RED, fs=21, bold=True)
    box(ax, 50, 14, 40, 28, "", fc=T_WARM, ec=GREY, lw=2)
    ax.text(70, 38, "shared prefix cache", ha="center", fontsize=19, fontweight="bold")
    for i in range(5):
        box(ax, 53 + i * 7, 26, 6, 6, "", fc=T_BLUE, ec=BLUE, round_=0.3)
    ax.text(70, 19.5, "blocks of the secret prompt", ha="center", fontsize=16, color=GREY)
    arrow(ax, 26, 42, 50, 33, color=BLUE, lw=2.5)
    ax.text(29, 47, "1. sends a secret prompt", fontsize=17, color=BLUE)
    arrow(ax, 26, 11, 50, 22, color=RED, lw=2.5)
    ax.text(29, 2, "2. sends probes that share\n    the first L tokens, or not", fontsize=17, color=RED)
    ax.text(98, 46, "3. times the first token", fontsize=19, fontweight="bold")
    box(ax, 98, 31, 14, 7, "", fc=SAGE, ec=SAGE)
    ax.text(114, 34.5, "hit: prefix already cached", fontsize=17, va="center")
    box(ax, 98, 17, 48, 7, "", fc=RED, ec=RED)
    ax.text(99, 12, "miss: the whole prompt is prefilled", fontsize=17, va="center")
    arrow(ax, 98, 6, 146, 6, color=GREY, lw=2)
    ax.text(146, 3, "time to first token", ha="right", va="center", fontsize=16, color=GREY)
    save(fig, "fig_side_channel.png")


def fig_isolation():
    """Isolation scope against hit rate. Facts copied from the slides 'Prefix-cache side channels' and 'Mitigations':
    Auditing paper (global sharing found at 7 providers), OpenAI and Claude API per organisation, cache salt in vLLM and
    TensorRT-LLM; ours (1 x L40S): vLLM 0.30 honours the salt (AUC 0.38 to 0.65), SGLang 0.5.20 ignores it."""
    fig, ax = wide(h=5.6)
    ax.add_patch(FancyArrowPatch((4, 40), (146, 40), arrowstyle="<|-|>", mutation_scale=30, color=GREY, lw=3))
    ax.text(4, 47, "more sharing: more cache hits", fontsize=18, color=SAGE, fontweight="bold", va="center")
    ax.text(146, 47, "more isolation: less timing leak", fontsize=18, color=BLUE, fontweight="bold", ha="right",
            va="center")
    stops = [
        (22, "global", "Auditing paper: found at\n7 API providers; at least 5\nchanged after disclosure", RED, T_RED),
        (75, "per organisation", "OpenAI: not shared across\norganisations; Claude API: per\norganisation, per workspace", CREAM, T_CREAM),
        (128, "per user (cache salt)", "vLLM, TensorRT-LLM: salt in the\nfirst block hash. Ours: vLLM 0.30\nhonours it, SGLang 0.5.20 ignores it", BLUE, T_BLUE),
    ]
    for x, name, sub, ec, fc in stops:
        ax.add_patch(plt.Circle((x, 40), 1.8, color=ec, zorder=3))
        box(ax, x - 21, 1, 42, 23, "", fc=fc, ec=ec, lw=2)
        ax.text(x, 19.5, name, ha="center", fontsize=19, fontweight="bold", color=ec, va="center")
        ax.text(x, 9.5, sub, ha="center", va="center", fontsize=16, linespacing=1.3)
        ax.plot([x, x], [24, 38], color=ec, lw=2, ls="--")
    save(fig, "fig_isolation.png")


def fig_frameworks():
    """Four frameworks as layers: Dynamo on top of three engines. Text copied from the slide 'Frameworks compared'
    (versions read: vLLM v0.32.0, TensorRT-LLM docs = v1.4.0rc1, Dynamo docs v1.6.0, SGLang docs without a version)."""
    fig, ax = wide(h=6.0)
    box(ax, 18, 46.5, 132, 13.5, "", fc=T_RED, ec=RED, lw=2.5)
    ax.text(20, 56.5, "Dynamo (docs v1.6.0): a layer over the engines", fontsize=19, fontweight="bold", color=RED,
            va="center")
    for i, t in enumerate(["KV-aware router, Planner", "KVBM tiers G1 to G4, or\nLMCache, HiCache, FlexKV",
                           "NIXL, GPU to GPU"]):
        box(ax, 20 + i * 43.5, 47.8, 41.5, 6.5, t, fc="white", ec=RED, fs=15)
    rows = ["reuse", "offload", "transfer\nfor PD", "routing"]
    cols = [
        ("vLLM (v0.32.0)", BLUE, T_BLUE, ["hashed prefix blocks, LRU", "OffloadingConnector,\nLMCache, tiering spec",
                                          "Nixl and Mooncake\nconnectors (experimental)", "not in the docs read"]),
        ("SGLang", SAGE, T_SAGE, ["radix tree, token level, LRU", "HiCache: host and\nstorage L3",
                                  "Mooncake or NIXL\nbackend", "cache-aware router\n(ours: best of 4, 1 seed)"]),
        ("TensorRT-LLM (v1.4.0rc1)", CREAM, T_CREAM, ["blocks, radix search tree,\npartial reuse",
                                                      "host_cache_size,\npriority retention",
                                                      "NIXL cache transceiver\n(UCX default)", "through Dynamo"]),
    ]
    rh, top = 8.6, 34
    for r, name in enumerate(rows):
        ax.text(0, top - r * (rh + 0.6) + rh / 2 - 1, name, fontsize=17, fontweight="bold", color=GREY, va="center")
    for c, (name, ec, fc, cells) in enumerate(cols):
        x = 18 + c * 44.5
        ax.text(x + 21, 43.6, name, ha="center", fontsize=19, fontweight="bold", color=ec, va="center")
        for r, t in enumerate(cells):
            box(ax, x, top - r * (rh + 0.6) - 1, 42, rh, t, fc=fc, ec=ec, fs=15, lw=1.5)
    save(fig, "fig_frameworks.png")


def fig_open():
    """Illustration (no data): the three open problems of the closing slide."""
    fig, ax = wide()
    titles = ["1. Reuse beyond exact prefixes", "2. Lossy methods in real use", "3. Sharing against isolation"]
    for i, t in enumerate(titles):
        ax.text(i * 51, 52, t, fontsize=18, fontweight="bold", va="center")
        if i:
            ax.plot([i * 51 - 2.5, i * 51 - 2.5], [0, 55], color=LINE, lw=1.5)
    # 1: one early edit, every later block misses
    for r, (y, lab) in enumerate(((36, "cached"), (24, "new"))):
        ax.text(0, y + 2.5, lab, fontsize=16, color=GREY, va="center")
        for q in range(7):
            miss = r == 1 and q >= 1
            box(ax, 9 + q * 5.6, y, 4.8, 5, "", fc=T_RED if miss else T_BLUE, ec=RED if (r == 1 and q == 1) else (RED if miss else BLUE),
                lw=3 if (r == 1 and q == 1) else 1.5, round_=0.3)
    ax.text(9 + 5.6 + 2.4, 21.5, "edited", ha="center", va="top", fontsize=15, color=RED)
    ax.text(0, 12, "one early token changes:\nevery later block misses.\nCacheBlend, VLCache: reuse\nbeyond the prefix", fontsize=16,
            va="center", linespacing=1.3)
    # 2: an evicted token is asked for later
    for q in range(10):
        kept = q in (0, 1, 4, 7, 8, 9)
        box(ax, 51 + q * 4.3, 36, 3.7, 5, "", fc=SAGE if kept else "white", ec=SAGE if kept else LINE, lw=1.5, round_=0.3)
    ax.text(51, 44, "turn 1: tokens kept after eviction", fontsize=15, color=GREY, va="center")
    box(ax, 51, 22, 30, 6, "turn 2 asks about", fc=T_CREAM, ec=CREAM, fs=15)
    arrow(ax, 70, 28, 51 + 2 * 4.3 + 1.8, 35.5, color=RED, lw=2.5)
    ax.text(51, 11, "KIVI, H2O, SnapKV, MagicPIG:\nbenchmark quality only. We\nmeasured FP8 and INT4 weights", fontsize=16,
            va="center", linespacing=1.3)
    # 3: hit rate against leak
    ax.add_patch(FancyArrowPatch((104, 34), (148, 34), arrowstyle="<|-|>", mutation_scale=24, color=GREY, lw=2.5))
    ax.text(104, 40, "share: hits + leak", fontsize=16, color=SAGE, fontweight="bold", va="center")
    ax.text(148, 28, "salt: no leak, no hits", fontsize=16, color=BLUE, fontweight="bold", va="center", ha="right")
    ax.text(104, 12, "a leak from one probe on our\nidle L40S. Hybrid models add\na gap: caching a fixed state", fontsize=16,
            va="center", linespacing=1.3)
    save(fig, "fig_open.png")


def fig_summary():
    """Closing map. Our evidence copied from the slide 'Summary': FP8 weights + KV about 2x users (L4); prefix cache
    L4 +9 points (1 seed), L40S +2 to 4 points (3 seeds); routing wins by balance (cache-aware best of 4, 1 seed); offload
    hit +10 to +13 points, SLO gain only on a busy L4 (1 seed); PD split failed on L4."""
    fig, ax = wide(h=5.8)
    ax.text(0, 55, "What we would turn on, in order (Qwen3-4B on L4 and L40S)", fontsize=20, fontweight="bold",
            va="center")
    steps = [
        ("1  FP8 weights + KV", "about 2x the users of\nbf16 (L4); the KV part\ncounts near the pool limit"),
        ("2  Prefix cache", "L4 +9 points (1 seed),\nL40S +2 to 4 (3 seeds);\ntiming leak measured"),
        ("3  Balanced routing", "cache-aware router best\nof 4 (1 seed): wins by\nbalance, not by reuse"),
        ("4  Large host pool", "hit +10 to +13 points;\nSLO gain only on a busy\nL4 (1 seed)"),
    ]
    w, gap = 34.5, 3.0
    for i, (t, s) in enumerate(steps):
        x = i * (w + gap)
        box(ax, x, 28, w, 23, "", fc=T_SAGE, ec=SAGE, lw=2.5)
        ax.text(x + 1.6, 47, t, fontsize=19, fontweight="bold", color=SAGE, va="center")
        ax.text(x + 1.6, 36, s, fontsize=16, va="center", linespacing=1.3)
        if i < 3:
            arrow(ax, x + w + 0.2, 39.5, x + w + gap - 0.2, 39.5, color=SAGE, lw=2.5, ms=14)
    others = [
        ("Fixed at training", "GQA, MQA, MLA, sliding\nwindow, hybrid layers:\npick the model", BLUE, T_BLUE),
        ("Lossy, untested", "eviction (StreamingLLM,\nH2O, SnapKV), MagicPIG", CREAM, T_CREAM),
        ("Failed on our L4", "prefill/decode split: one\nprefill queue, not the\ntransfer", RED, T_RED),
        ("Always on", "PagedAttention: in every\nrun we made", GREY, T_WARM),
    ]
    for i, (t, s, ec, fc) in enumerate(others):
        x = i * (w + gap)
        box(ax, x, 1, w, 22, "", fc=fc, ec=ec, lw=2)
        ax.text(x + 1.6, 18, t, fontsize=19, fontweight="bold", color=ec, va="center")
        ax.text(x + 1.6, 8.5, s, fontsize=16, va="center", linespacing=1.3)
    save(fig, "fig_summary.png")


if __name__ == "__main__":
    fig_kv_growth()
    fig_kv_bytes()
    fig_kv_arch()
    fig_paged()
    fig_radix()
    fig_eviction()
    fig_tiers()
    fig_ours_prefix()
    fig_ours_hicache()
    fig_sim_host()
    fig_ours_pd()
    fig_hybrid()
    fig_quant()
    fig_offload_six()
    fig_pd_transfer()
    fig_routing()
    fig_mm_tokens()
    fig_mm_reuse()
    fig_side_channel()
    fig_isolation()
    fig_frameworks()
    fig_open()
    fig_summary()

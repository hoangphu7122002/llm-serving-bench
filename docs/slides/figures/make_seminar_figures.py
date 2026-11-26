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

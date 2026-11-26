"""Chapter 2 figures (background: prefill and decode, KV cache, paging, batching, prefix reuse, PD split, speculation).

    python3 docs/report/figures/src/ch02_figs.py            (from the repository root; needs numpy, matplotlib)

Most figures are sketches. The numbers that appear in them come from the constants below, each marked as
measured (a run), modelled (arithmetic on the model architecture or a formula) or assumed (a choice made to draw
the picture). Outputs: docs/report/figures/fig-ch02-*.png and docs/report/figures/data/ch02-*.csv (see data/SOURCES.txt).
"""
from __future__ import annotations

import csv
from pathlib import Path
import sys

import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import DATA, plt, save  # noqa: E402

BLUE, ORANGE, GREEN, PINK, GREY, RED, YELLOW = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#666666", "#B2182B", "#E69F00"
LIGHT = {"A": "#9ECAE1", "B": "#FDD0A2", "C": "#C7E9C0", "D": "#DADAEB", "E": "#F2F2F2"}

# ---- constants -------------------------------------------------------------------------------------------------------
LAYERS, Q_HEADS, KV_HEADS, HEAD_DIM = 36, 32, 8, 128  # Qwen3-4B, cached config.json (Chapter 4, Table 4.1)
KV_BYTES_BF16 = 2 * LAYERS * KV_HEADS * HEAD_DIM * 2  # modelled: 147,456 (Chapter 4, Eq. 4.4)
KV_BYTES_FP8 = KV_BYTES_BF16 // 2  # modelled: 73,728
IN_TOK, OUT_TOK = 2004, 96  # mean request of the assistant mix as sent (note 12, header): measured
PREFILL_MS_TOK = 0.197  # measured on an idle L4, FP8, run 8a (note 12 section 4)
DECODE_MS = 21.6  # measured idle decode step on the L4, FP8 (note 12 section 4)
POOL_TOKENS = 200_067  # KV pool SGLang logged on one L4 in run 24a (note 32 section 4): measured
RESERVE_TOKENS = 8192  # assumed maximum length that a contiguous allocator would reserve per request (illustration)


def box(ax, x, y, w, h, text="", fc="#F2F2F2", ec="#333333", fs=7.2, bold=False, ls="-", lw=0.9, hatch=None, r=0.5, tc="black"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, hatch=hatch))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", linespacing=1.25, color=tc)


def rect(ax, x, y, w, h, fc="#F2F2F2", ec="#333333", lw=0.8, hatch=None, text="", fs=6.5, tc="black"):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, hatch=hatch))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc)


def arrow(ax, x1, y1, x2, y2, style="-|>", ls="-", color="#333333", rad=0.0, lw=0.9, ms=9):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=ms, lw=lw, color=color, ls=ls, connectionstyle=f"arc3,rad={rad}"))


def write_csv(name: str, header: list[str], rows: list[list]) -> None:
    with open(DATA / name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ---- 1. prefill and decode ------------------------------------------------------------------------------------------
def fig_prefill_decode():
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0), gridspec_kw={"wspace": 0.06})
    for ax in axes:
        ax.set_xlim(0, 50)
        ax.set_ylim(0, 40)
        ax.axis("off")
    # left: prefill
    ax = axes[0]
    ax.text(25, 38.3, "Prefill: one pass over the whole prompt", ha="center", fontsize=8.2, fontweight="bold")
    for i in range(8):
        rect(ax, 3 + i * 5.3, 28, 4.6, 4.6, fc=LIGHT["A"], text=f"p{i + 1}", fs=6.5)
    ax.text(3, 34.2, "prompt tokens (all known)", fontsize=6.6, ha="left")
    arrow(ax, 25, 27.4, 25, 20.8, lw=1.4, ms=11)
    box(ax, 6, 15.2, 38, 5.2, "model: all 8 tokens in parallel,\nweights read once", fc="#FFF7E6", fs=6.6)
    arrow(ax, 25, 14.7, 25, 9.0, lw=1.4, ms=11)
    rect(ax, 20.2, 3.3, 4.8, 4.8, fc=LIGHT["B"], text="a1", fs=6.5)
    ax.text(26.2, 5.7, "first answer token", fontsize=6.6, va="center", ha="left")
    ax.text(25, 0.2, "bound by arithmetic when the prompt is long", fontsize=6.4, ha="center", style="italic", color=GREY)
    # right: decode
    ax = axes[1]
    ax.text(25, 38.3, "Decode: one token per step", ha="center", fontsize=8.2, fontweight="bold")
    n_ctx = 8
    for r, y in enumerate((28.4, 19.0, 9.6)):
        for i in range(n_ctx + r):
            colr = LIGHT["A"] if i < n_ctx else LIGHT["B"]
            rect(ax, 1.2 + i * 3.4, y, 3.0, 3.6, fc=colr, lw=0.6)
        arrow(ax, 1.2 + (n_ctx + r) * 3.4 + 0.3, y + 1.8, 1.2 + (n_ctx + r) * 3.4 + 3.2, y + 1.8, lw=1.1, ms=8)
        rect(ax, 1.2 + (n_ctx + r) * 3.4 + 3.6, y, 3.0, 3.6, fc=LIGHT["B"], ec="#222222", lw=1.3)
        ax.text(1.2 + (n_ctx + r) * 3.4 + 7.2, y + 1.8, f"step {r + 1}: a{r + 2}", fontsize=6.4, va="center")
    ax.text(1.2, 34.3, "stored keys and values (KV cache) of all earlier tokens", fontsize=6.4, ha="left")
    ax.text(25, 0.2, "bound by memory: every step reads all weights and all KV", fontsize=6.4, ha="center", style="italic", color=GREY)
    fig.text(0.5, -0.05, f"Measured on an idle L4 (FP8): a prompt of {IN_TOK:,} tokens prefills in {IN_TOK * PREFILL_MS_TOK / 1000:.3f} s; "
             f"each decode step then takes {DECODE_MS} ms.", ha="center", fontsize=7)
    save(fig, "fig-ch02-prefill-decode.png")


# ---- 2. KV growth and attention variants ------------------------------------------------------------------------------
def fig_kv_growth():
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.8), gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.38})
    ax = axes[0]
    t_pre = IN_TOK * PREFILL_MS_TOK / 1000.0
    t_end = t_pre + (OUT_TOK - 1) * DECODE_MS / 1000.0
    rows = []
    for dtype, nbytes, colr, ls in (("bf16", KV_BYTES_BF16, BLUE, "-"), ("FP8", KV_BYTES_FP8, ORANGE, "--")):
        ts = [0.0, t_pre] + [t_pre + k * DECODE_MS / 1000.0 for k in range(1, OUT_TOK)]
        toks = [0, IN_TOK] + [IN_TOK + k for k in range(1, OUT_TOK)]
        mb = [n * nbytes / 1e6 for n in toks]
        ax.plot(ts, mb, ls, color=colr, lw=1.6, label=f"{dtype}: {nbytes:,} B per token")
        rows += [[dtype, round(t, 4), n, round(m, 2)] for t, n, m in zip(ts, toks, mb)]
    ax.axvline(t_pre, color=GREY, lw=0.8, ls=":")
    ax.text(t_pre + 0.04, 165, "first token", fontsize=7, color=GREY, rotation=90, va="bottom")  # between the two lines, clear of the legend
    ax.text(0.02, 308, "prefill", fontsize=7.2, color=GREY)
    ax.text(1.5, 215, "decode: one token added per step", fontsize=7.2, color=GREY, ha="center")
    end_bf = (IN_TOK + OUT_TOK - 1) * KV_BYTES_BF16 / 1e6
    ax.annotate(f"{end_bf:,.0f} MB at the end", xy=(t_end, end_bf), xytext=(1.2, 262), fontsize=7, arrowprops=dict(arrowstyle="-", lw=0.6, color=GREY), ha="center")
    ax.set_xlabel("time since the request was sent (s)")
    ax.set_ylabel("KV cache of one request (MB)")
    ax.set_xlim(0, 2.6)
    ax.set_ylim(0, 330)
    ax.legend(loc="lower right", frameon=False)
    ax.set_title("(a) one request of the mean size (modelled)", loc="left")
    write_csv("ch02-kv-growth.csv", ["dtype", "t_s", "tokens", "kv_mb"], rows)
    # (b) bytes per token for attention variants
    ax = axes[1]
    variants = [("MHA\n32 KV heads", 32), ("GQA (Qwen3-4B)\n8 KV heads", 8), ("MQA\n1 KV head", 1)]
    vals = [2 * LAYERS * h * HEAD_DIM * 2 for _, h in variants]
    bars = ax.bar(range(3), [v / 1000 for v in vals], color=["#BBBBBB", BLUE, "#BBBBBB"], edgecolor="#222222", lw=0.8, width=0.62)
    for i, v in enumerate(vals):
        ax.text(i, v / 1000 + 10, f"{v:,}", ha="center", fontsize=7.2)
    ax.set_xticks(range(3))
    ax.set_xticklabels([n for n, _ in variants], fontsize=7)
    ax.set_ylabel("KV bytes per token, bf16 (thousand)")
    ax.set_ylim(0, 700)
    ax.set_title("(b) the number of KV heads sets the size", loc="left")
    ax.grid(axis="x", alpha=0)
    write_csv("ch02-kv-variants.csv", ["variant", "kv_heads", "bytes_per_token_bf16"], [[n.replace("\n", " "), h, v] for (n, h), v in zip(variants, vals)])
    save(fig, "fig-ch02-kv-growth.png")


# ---- 3. PagedAttention ------------------------------------------------------------------------------------------------
def fig_paged():
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.5), gridspec_kw={"width_ratios": [1, 1.65], "wspace": 0.05})
    ax = axes[0]
    ax.set_xlim(0, 30)
    ax.set_ylim(0, 40)
    ax.axis("off")
    ax.text(15, 38.2, "Contiguous slots", ha="center", fontsize=8.2, fontweight="bold")
    used = IN_TOK + OUT_TOK
    # draw reserved bars for two requests, scaled to RESERVE_TOKENS = 22 width units
    scale = 26.0 / RESERVE_TOKENS
    for k, (y, lab) in enumerate(((27, "request A"), (14, "request B"))):
        u = (used if k == 0 else 1180)
        ax.text(1, y + 6.0, lab, fontsize=7)
        rect(ax, 2, y, u * scale, 4.6, fc=LIGHT["A"] if k == 0 else LIGHT["B"])
        rect(ax, 2 + u * scale, y, (RESERVE_TOKENS - u) * scale, 4.6, fc="white", hatch="////", lw=0.8)
        if k == 0:
            ax.text(2 + u * scale / 2, y + 2.3, f"{u:,}", ha="center", va="center", fontsize=6.2)
        else:  # bar too narrow for the label: put it on the hatch, on a white patch
            ax.text(2 + u * scale + 0.6, y + 2.3, f"{u:,}", ha="left", va="center", fontsize=6.2,
                    bbox=dict(fc="white", ec="none", pad=0.6))
    waste = (RESERVE_TOKENS - used) / RESERVE_TOKENS
    ax.text(15, 8.2, f"each slot is reserved for {RESERVE_TOKENS:,} tokens (assumed);\nhatched: reserved and unused\n({waste:.0%} for request A)", fontsize=6.5, ha="center", va="top", linespacing=1.4)
    # right: paged
    ax = axes[1]
    ax.set_xlim(0, 60)
    ax.set_ylim(0, 40)
    ax.axis("off")
    ax.text(30, 38.2, "Paged: blocks of fixed size, anywhere in memory", ha="center", fontsize=8.2, fontweight="bold")
    n_phys, pw, gap, x0 = 8, 6.0, 1.0, 2.0
    px = [x0 + i * (pw + gap) for i in range(n_phys)]
    py = 17.0
    a_map, b_map = [0, 2, 6], [0, 4]  # P0 holds the prefix block that A and B share
    colors = {0: LIGHT["C"], 2: LIGHT["A"], 6: LIGHT["A"], 4: LIGHT["B"]}
    for i in range(n_phys):
        rect(ax, px[i], py, pw, 4.6, fc=colors.get(i, "white"), text=f"P{i}", fs=6.8)
    ax.text(0.2, py + 2.3, "", fontsize=6)
    ya, yb = 30.0, 4.0
    ax.text(x0, ya + 6.0, "request A: logical blocks and block table", fontsize=6.8)
    for i, p in enumerate(a_map):
        x = 3 + i * 8.0
        rect(ax, x, ya, 6.4 if i < 2 else 4.0, 4.6, fc=LIGHT["C"] if i == 0 else LIGHT["A"], text=f"L{i}", fs=6.8)
        arrow(ax, x + 3.2, ya - 0.2, px[p] + pw / 2, py + 4.8, color="#1f4e79", lw=0.8, ms=7)
    rect(ax, 3 + 2 * 8.0 + 4.0, ya, 2.4, 4.6, fc="white", hatch="////", lw=0.6)  # unused tail
    ax.text(31, ya + 2.3, "L0 -> P0, L1 -> P2, L2 -> P6", fontsize=6.6, va="center")
    ax.text(x0, yb + 6.0, "request B: logical blocks and block table", fontsize=6.8)
    for i, p in enumerate(b_map):
        x = 3 + i * 8.0
        rect(ax, x, yb, 6.4 if i == 0 else 4.4, 4.6, fc=LIGHT["C"] if i == 0 else LIGHT["B"], text=f"L{i}", fs=6.8)
        arrow(ax, x + 3.2, yb + 4.8, px[p] + pw / 2 + (1.0 if p == 0 else 0), py - 0.2, color=ORANGE, lw=0.8, ms=7)
    rect(ax, 3 + 8.0 + 4.4, yb, 2.0, 4.6, fc="white", hatch="////", lw=0.6)  # unused tail
    ax.text(31, yb + 2.3, "L0 -> P0 (shared with A), L1 -> P4", fontsize=6.6, va="center")
    ax.text(30, 0.0, "", fontsize=6)
    fig.text(0.5, -0.02, "A block holds 16 tokens in the vLLM runs of this study and 1 token in the SGLang runs (note 20); the sketch draws small blocks. Hatched: unused part.", ha="center", fontsize=6.4, color=GREY)
    save(fig, "fig-ch02-paged.png")


# ---- 4. batching ------------------------------------------------------------------------------------------------------
def _schedule_static(lengths: list[int], slots: int):
    t, out = 0, []
    for i in range(0, len(lengths), slots):
        batch = lengths[i : i + slots]
        m = max(batch)
        for s, L in enumerate(batch):
            out.append((s, t, L, i + s))
        t += m
    return out, t


def _schedule_continuous(lengths: list[int], slots: int):
    free = [0] * slots
    out = []
    for k, L in enumerate(lengths):
        s = int(np.argmin(free))
        out.append((s, free[s], L, k))
        free[s] += L
    return out, max(free)


def fig_batching():
    lengths = [4, 9, 3, 6, 5, 4, 8, 2]  # output tokens per request: assumed, only for the picture
    slots = 4
    fig, axes = plt.subplots(2, 1, figsize=(6.8, 3.9), sharex=True, gridspec_kw={"hspace": 0.55})
    pal = ["#9ECAE1", "#FDD0A2", "#C7E9C0", "#DADAEB", "#FCCDE5", "#FFFFB3", "#BEBADA", "#D9D9D9"]
    totals = {}
    for ax, (name, fn) in zip(axes, (("(a) static batching: a batch ends with its longest request", _schedule_static), ("(b) continuous batching: a slot is refilled after every step", _schedule_continuous))):
        sched, total = fn(lengths, slots)
        totals[name[:3]] = total
        for s, t0, L, k in sched:
            ax.add_patch(Rectangle((t0, s), L, 0.84, fc=pal[k], ec="#333333", lw=0.8))
            ax.text(t0 + L / 2, s + 0.42, f"r{k + 1}", ha="center", va="center", fontsize=6.8)
        if fn is _schedule_static:
            for i in range(0, len(lengths), slots):
                batch = lengths[i : i + slots]
                m = max(batch)
                t0 = sum(max(lengths[j : j + slots]) for j in range(0, i, slots))
                for s, L in enumerate(batch):
                    if L < m:
                        ax.add_patch(Rectangle((t0 + L, s), m - L, 0.84, fc="white", ec="#888888", lw=0.5, hatch="////"))
        ax.set_ylim(-0.1, slots)
        ax.set_yticks([i + 0.42 for i in range(slots)])
        ax.set_yticklabels([f"slot {i + 1}" for i in range(slots)], fontsize=7)
        ax.set_xlim(0, 21)
        ax.set_title(name, loc="left", fontsize=8.3)
        ax.axvline(total, color=RED, lw=1.0, ls="--")
        ax.text(total + 0.2, slots - 0.55, f"all done after {total} steps", color=RED, fontsize=7, va="center")
        ax.set_xticks(range(0, 22, 2))
        ax.tick_params(axis="x", labelbottom=True)
        ax.grid(False)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[1].set_xlabel("decode steps (each step produces one token per running request)")
    write_csv("ch02-batching.csv", ["policy", "slot", "start_step", "length", "request"], [[("static" if i == 0 else "continuous"), s, t0, L, k + 1] for i, fn in enumerate((_schedule_static, _schedule_continuous)) for s, t0, L, k in fn(lengths, slots)[0]])
    save(fig, "fig-ch02-batching.png")
    return totals


# ---- 5. radix tree ----------------------------------------------------------------------------------------------------
def fig_radix():
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 48)
    ax.axis("off")

    def node(x, y, w, text, fc="#F2F2F2", ec="#333333", lw=0.9, fs=6.6):
        box(ax, x, y, w, 7.4, text, fc=fc, ec=ec, fs=fs, lw=lw, r=0.8)

    node(2, 20, 11, "root", fc="#EEEEEE")
    node(18, 20, 18, "chat template")
    node(42, 33, 23, "user A, turn 1\nquestion 1 + answer 1")
    node(70, 33, 28, "turn 2: question 2\n+ answer 2", fc="#FFE4B5", ec=ORANGE, lw=1.6)
    node(42, 7, 23, "user B, turn 1\nquestion 1 + answer 1")
    node(70, 7, 28, "turn 2: question 2\n+ answer 2")
    for (x1, y1, x2, y2, col, lw) in ((13, 23.7, 18, 23.7, "#333333", 0.9), (36, 25, 42, 36.0, ORANGE, 1.6), (36, 22, 42, 11.0, "#333333", 0.9), (65, 36.7, 70, 36.7, ORANGE, 1.6), (65, 10.7, 70, 10.7, "#333333", 0.9)):
        arrow(ax, x1, y1, x2, y2, color=col, lw=lw, ms=8)
    ax.text(1, 44.5, "radix tree of token sequences kept in GPU memory; each node holds the KV entries of its tokens", fontsize=7.2, ha="left")
    ax.text(70, 27.2, "new request of user A, turn 3:\nthe whole orange path is reused,\nonly question 3 is prefilled", fontsize=6.6, color=ORANGE, va="top", ha="left", linespacing=1.35)
    ax.text(1, 3.5, "Token counts are left out: the sketch shows the structure. In our runs 14.9 % of the prompt tokens were hits (Chapter 5).", fontsize=6.3, color=GREY, ha="left")
    save(fig, "fig-ch02-radix.png")


# ---- 6. prefill/decode split ------------------------------------------------------------------------------------------
def fig_pd_split():
    fig, ax = plt.subplots(figsize=(6.8, 3.7))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")
    kv_mb = IN_TOK * KV_BYTES_FP8 / 1e6
    # (a) colocated
    ax.text(1, 53.5, "(a) one GPU does both phases", fontsize=8.2, fontweight="bold")
    ax.text(1, 46.5, "GPU", fontsize=7, va="center")
    x = 10
    seq = [("d", 6)] * 4 + [("p", 22)] + [("d", 6)] * 5
    for kind, w in seq:
        if kind == "d":
            rect(ax, x, 43.5, w - 0.6, 6, fc=LIGHT["A"], text="d", fs=6.2)
        else:
            rect(ax, x, 43.5, w - 0.6, 6, fc=LIGHT["B"], text="prefill of a long prompt", fs=6.4)
        x += w
    ax.annotate("", xy=(10 + 24, 41.2), xytext=(10 + 24 + 22, 41.2), arrowprops=dict(arrowstyle="<->", lw=0.9, color=RED))
    ax.text(10 + 24 + 11, 38.3, "every running request waits here", fontsize=6.8, color=RED, ha="center")
    # (b) split
    ax.text(1, 31.5, "(b) the phases run on two GPUs; the KV cache moves between them", fontsize=8.2, fontweight="bold")
    ax.text(1, 24.0, "GPU P", fontsize=7, va="center")
    ax.text(1, 11.0, "GPU D", fontsize=7, va="center")
    rect(ax, 10, 21.0, 24, 6, fc=LIGHT["B"], text="prefill of request A", fs=6.4)
    rect(ax, 35, 21.0, 18, 6, fc=LIGHT["B"], text="prefill of B", fs=6.4)
    x = 10
    for i in range(15):
        rect(ax, x, 8.0, 5.4, 6, fc=LIGHT["A"], text="d", fs=6.2)
        x += 6
    arrow(ax, 34, 20.6, 40, 14.6, color=ORANGE, lw=1.4, ms=10)
    arrow(ax, 53, 20.6, 62, 14.6, color=ORANGE, lw=1.4, ms=10)
    ax.text(41, 17.6, "KV of A", fontsize=6.8, color=ORANGE, ha="left")
    ax.text(63, 17.6, "KV of B", fontsize=6.8, color=ORANGE, ha="left")
    ax.text(1, 3.2, f"A request of {IN_TOK:,} tokens moves {kv_mb:.0f} MB of KV cache (FP8, modelled: {IN_TOK:,} x {KV_BYTES_FP8:,} B). The decode GPU never stops for a prefill,\n"
            "but the transfer costs time, and a long prompt still waits for its turn on GPU P.", fontsize=6.5, ha="left", va="center", linespacing=1.4)
    save(fig, "fig-ch02-pd-split.png")


# ---- 7. speculative decoding ------------------------------------------------------------------------------------------
def spec_tokens(alpha: float, gamma: int) -> float:
    """Expected tokens per verification pass: sum_{k=0..gamma} alpha^k (accepted run plus the token of the pass)."""
    return (1 - alpha ** (gamma + 1)) / (1 - alpha) if alpha < 1 else gamma + 1


def spec_speedup(alpha: float, gamma: int, c: float) -> float:
    """Tokens per unit of large-model time; one pass costs 1 and each draft step costs c (modelled, memory-bound decode)."""
    return spec_tokens(alpha, gamma) / (1 + gamma * c)


def fig_spec():
    fig = plt.figure(figsize=(6.8, 2.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1], wspace=0.28)
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 60)
    ax.set_ylim(0, 36)
    ax.axis("off")
    ax.set_title("(a) one verification pass", loc="left", fontsize=8.3)
    ax.text(0, 31.2, "plain decoding: three large-model steps give 3 tokens", fontsize=6.6, va="center")
    for i in range(3):
        rect(ax, 2 + i * 12, 24.6, 11, 5.0, fc=LIGHT["A"], text="large step", fs=6.4)
    ax.text(0, 19.4, "speculative: draft 3 tokens, then one large pass", fontsize=6.6, va="center")
    for i in range(3):
        rect(ax, 2 + i * 4.2, 12.8, 3.8, 5.0, fc=LIGHT["C"], text=f"d{i + 1}", fs=6.0)
    rect(ax, 15.2, 12.8, 11, 5.0, fc=LIGHT["A"], text="large pass", fs=6.4)
    ax.text(28, 15.3, "d1 and d2 accepted, d3 rejected:\nthe pass still gives the correct\nnext token, so 3 tokens in all", fontsize=6.2, va="center", linespacing=1.35)
    ax.text(0, 4.6, "The large pass checks all drafts at once and costs\nabout one step, since decode is memory-bound.", fontsize=6.3, va="center", linespacing=1.4)
    ax2 = fig.add_subplot(gs[1])
    al = np.linspace(0.0, 0.98, 99)
    rows = []
    for c, ls, colr in ((0.1, "-", BLUE), (0.3, "--", ORANGE), (0.5, ":", GREEN)):
        y = [spec_speedup(a, 3, c) for a in al]
        ax2.plot(al, y, ls, color=colr, lw=1.6, label=f"draft cost c = {c}")
        rows += [[c, 3, round(a, 3), round(v, 4)] for a, v in zip(al, y)]
    ax2.axhline(1.0, color=GREY, lw=0.9)
    ax2.text(0.97, 0.96, "no speedup", fontsize=6.8, color=GREY, ha="right", va="top")
    ax2.set_xlabel("acceptance rate of a draft token")
    ax2.set_ylabel("tokens per unit of large-model time")
    ax2.set_ylim(0.4, 3.2)
    ax2.set_xlim(0, 1)
    ax2.legend(frameon=False, loc="upper left")
    ax2.set_title("(b) gamma = 3 (modelled)", loc="left", fontsize=8.3)
    write_csv("ch02-spec.csv", ["c", "gamma", "alpha", "speedup"], rows)
    save(fig, "fig-ch02-spec-decode.png")


# ---- 8. map of the serving stack --------------------------------------------------------------------------------------
def fig_stack():
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")
    layers = [
        ("clients and load", "users with think time; request mix", "Ch. 1, 3", 53),
        ("gateway and router", "length-aware and KV-aware routing, admission", "Ch. 6, 8", 44),
        ("engine scheduler", "continuous batching, chunked prefill, PD split", "Ch. 5, 6", 35),
        ("KV cache manager", "paged blocks, prefix reuse (radix tree), offload tiers", "Ch. 5, 7", 26),
        ("kernels and formats", "fused attention, FP8 and INT4 weights, speculation", "Ch. 5", 17),
        ("GPU", "L4: 24 GB, 300 GB/s, FP8 and bf16 tensor cores", "Ch. 4", 8),
    ]
    for name, what, ch, y in layers:
        box(ax, 1, y, 29, 7, name, fc="#F2F2F2", fs=7.0, bold=True, r=0.8)
        box(ax, 32, y, 49, 7, what, fc="white", fs=6.3, r=0.8)
        box(ax, 83, y, 15, 7, ch, fc="#FFF7E6", fs=6.8, r=0.8)
    for y in (53, 44, 35, 26, 17):
        arrow(ax, 15.5, y - 0.3, 15.5, y - 1.9, lw=0.9, ms=7)
    ax.text(32, 60.5, "what the layer decides", fontsize=7, color=GREY)
    ax.text(83, 60.5, "treated in", fontsize=7, color=GREY)
    ax.text(1, 0.8, "The study measures at the top (users, SLO tiers) and changes the layers below it one at a time.", fontsize=6.6, color=GREY)
    save(fig, "fig-ch02-stack.png")


def main():
    fig_prefill_decode()
    fig_kv_growth()
    fig_paged()
    totals = fig_batching()
    print("batching totals", totals)
    fig_radix()
    fig_pd_split()
    fig_spec()
    fig_stack()
    # numbers used in the text
    print("MHA bytes/token", 2 * LAYERS * 32 * HEAD_DIM * 2, "MQA", 2 * LAYERS * 1 * HEAD_DIM * 2)
    print("request KV MB bf16/FP8 at 2100 tokens", 2100 * KV_BYTES_BF16 / 1e6, 2100 * KV_BYTES_FP8 / 1e6)
    print("prompt KV MB fp8", IN_TOK * KV_BYTES_FP8 / 1e6, "bf16", IN_TOK * KV_BYTES_BF16 / 1e6)
    print("pool tokens / 2100", POOL_TOKENS / 2100, " pool GB fp8", POOL_TOKENS * KV_BYTES_FP8 / 1e9)
    print("reserve waste for 2100:", (RESERVE_TOKENS - 2100) / RESERVE_TOKENS)
    print("spec tokens a=.7 g=3", spec_tokens(0.7, 3), "speedups c=.1,.5", spec_speedup(0.7, 3, 0.1), spec_speedup(0.7, 3, 0.5))
    print("prefill s", IN_TOK * PREFILL_MS_TOK / 1000, "request s", IN_TOK * PREFILL_MS_TOK / 1000 + 95 * DECODE_MS / 1000)


if __name__ == "__main__":
    main()

"""Figure for lesson 01: how one L4 splits its memory, bf16 baseline against the final FP8 configuration.

Writes 01_memory_split.png next to this script. Run: python 01_memory_split.py
"""

from pathlib import Path

import matplotlib.pyplot as plt

# GiB per part, from the SGLang start-up logs ("avail mem" steps; the log's "GB" is GiB).
# Source bf16: server.log of results/g2-baseline-qwen3-4b/20260927-151950
#   weights 7.71; K+V 7.18 (52,311 tokens x 147,456 B, computed); free at the end 3.82;
#   other = pool step beyond K+V 2.14 + unnamed 0.02 + CUDA graphs 0.79 + 0.13 = 3.08 (computed).
# Source FP8: validate/server.log of results/runs/20261023-1225_session29a_one-l4-hicache-radix
#   weights 4.30; K+V 13.74 (200,084 tokens x 73,728 B, computed); free at the end 0.71;
#   other = pool step beyond K+V 2.05 + unnamed 0.57 + CUDA graphs 0.24 + 0.21 = 3.07 (computed).
# Usable card: 23,034 MiB = 22.49 GiB (nvidia-smi.txt of run 29a, 23,034 / 1,024);
# the rest, about 0.7 GiB, is in use before SGLang starts (computed: 22.49 - 21.79 bf16, 22.49 - 21.82 FP8).
DATA = {
    "bf16\nchunk 4,096": {"before": 0.70, "weights": 7.71, "kv": 7.18, "other": 3.08, "free": 3.82},
    "FP8 + FP8 KV\nchunk 256": {"before": 0.67, "weights": 4.30, "kv": 13.74, "other": 3.07, "free": 0.71},
}
TOKENS = {"bf16\nchunk 4,096": "52,311 tokens", "FP8 + FP8 KV\nchunk 256": "200,084 tokens"}

# Colour-blind-safe slots (blue, orange) plus neutrals for the parts that are not weights or cache.
PARTS = [
    ("before", "in use before start", "#d9d8d4", "#2b2b2b"),
    ("weights", "weights", "#2a78d6", "white"),
    ("kv", "K and V cache", "#eb6834", "white"),
    ("other", "pool extras, CUDA graphs", "#8f8e89", "white"),
    ("free", "free at the end", "#ffffff", "#2b2b2b"),
]
INK = "#1f1f1f"
MUTED = "#55544f"


def main() -> None:
    plt.rcParams.update({"font.size": 15, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=200)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    rows = list(DATA)
    for y, row in enumerate(rows):
        left = 0.0
        for key, _label, colour, text in PARTS:
            width = DATA[row][key]
            ax.barh(y, width, left=left, height=0.5, color=colour, edgecolor="white", linewidth=2)
            if key == "free":
                ax.barh(y, width, left=left, height=0.5, fill=False, edgecolor=MUTED, linewidth=1, hatch="//")
            if width >= 2.5:
                box = {"facecolor": "white", "edgecolor": "none", "pad": 1} if key == "free" else None
                ax.text(left + width / 2, y, f"{width:.2f}", ha="center", va="center", color=text, bbox=box)
            if key == "kv":
                ax.text(
                    left, y - 0.36, f"KV pool: {TOKENS[row]}", ha="left", va="bottom", color=INK, fontsize=13
                )
            left += width
    ax.set_yticks(range(len(rows)), rows, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 22.6)
    ax.set_xticks([0, 5, 10, 15, 20, 22.5], ["0", "5", "10", "15", "20", "22.5"], color=MUTED)
    ax.set_xlabel("GiB of one L4 (about 22.5 usable)", color=INK)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(axis="y", length=0)
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor=MUTED, hatch="//" if k == "free" else None)
        for k, _l, c, _t in PARTS
    ]
    fig.legend(
        handles,
        [lab for _k, lab, _c, _t in PARTS],
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=12,
        labelcolor=INK,
        bbox_to_anchor=(0.5, 0.0),
    )
    fig.subplots_adjust(left=0.22, right=0.97, top=0.93, bottom=0.36)
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=200, facecolor="white")


if __name__ == "__main__":
    main()

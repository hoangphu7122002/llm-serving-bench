"""Figure for lesson 03: one 2,100-token request in a contiguous slot against 16-token paged blocks.

Writes 03_block_table.png next to this script. Run: python 03_block_table.py
"""

from math import ceil
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

# Request size: mean request, 2,004 prompt + 96 answer = 2,100 tokens (report Chapter 4).
# Slot of 8,192 tokens: a round example, not any engine's setting (assumed).
# Block size 16: vLLM's default (docs/notes/41 section 1). Everything below is computed from these.
REQUEST = {"tokens": 2_100, "slot": 8_192, "block": 16}
# Which physical blocks of the pool slice the visible logical blocks land on. Illustrative only.
MAPPING = {"L0": 2, "L1": 9, "L2": 5, "L3": 12, "L130": 0, "L131": 7}
OTHER_REQUESTS = {1, 3, 4, 8, 10, 13}  # pool cells held by other requests, illustrative
POOL_CELLS = 14

BLUE, GREY = "#2a78d6", "#8f8e89"
INK, MUTED = "#1f1f1f", "#55544f"


def partial_box(ax, x, y, w, h, used_share, label, text_colour="white"):
    """A box filled with BLUE for the used share and hatched for the empty rest."""
    ax.add_patch(Rectangle((x, y), w, h, facecolor="white", edgecolor=MUTED, hatch="//", linewidth=1))
    ax.add_patch(Rectangle((x, y), w * used_share, h, facecolor=BLUE, edgecolor=MUTED, linewidth=1))
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", color=text_colour, fontsize=13)


def main() -> None:
    tokens, slot, block = REQUEST["tokens"], REQUEST["slot"], REQUEST["block"]
    unused_slot = (slot - tokens) / slot
    blocks = ceil(tokens / block)
    empty = blocks * block - tokens
    last_used = block - empty

    plt.rcParams.update({"font.size": 15, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(8, 7.2), dpi=200)
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 16)
    ax.set_ylim(-1.6, 12.8)
    ax.axis("off")

    # (a) contiguous slot
    ax.text(0, 12.3, f"(a) One contiguous slot of {slot:,} tokens", color=INK, fontsize=15, weight="bold")
    partial_box(ax, 0, 10.4, 16, 1.2, tokens / slot, "")
    ax.text(16 * tokens / slot / 2, 11.0, f"{tokens:,} used", ha="center", va="center", color="white")
    ax.text(
        16 * (1 + tokens / slot) / 2,
        11.0,
        f"{slot - tokens:,} reserved, unused ({unused_slot:.0%})",
        ha="center",
        va="center",
        color=INK,
        fontsize=13,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 2},
    )

    # (b) block table -> physical pool
    ax.text(0, 8.9, f"(b) Paged: {blocks} blocks of {block} tokens", color=INK, fontsize=15, weight="bold")
    ax.text(0, 8.1, "block table (logical blocks of this request)", color=MUTED, fontsize=12)
    logical_x = {"L0": 0.4, "L1": 2.6, "L2": 4.8, "L3": 7.0, "L130": 11.2, "L131": 13.4}
    for name, x in logical_x.items():
        share = last_used / block if name == "L131" else 1.0
        partial_box(ax, x, 6.4, 2.0, 1.2, share, name, text_colour="white" if share == 1.0 else INK)
    ax.text(10.1, 7.0, "...", ha="center", va="center", color=INK, fontsize=20)
    ax.text(14.4, 8.1, f"{last_used} of {block} used", ha="center", va="bottom", color=INK, fontsize=12)

    cell = 16 / POOL_CELLS
    for i in range(POOL_CELLS):
        mine = i in MAPPING.values()
        colour = BLUE if mine else (GREY if i in OTHER_REQUESTS else "white")
        ax.add_patch(
            Rectangle(
                (i * cell, 2.2), cell, 1.2, facecolor=colour, edgecolor="white" if mine else MUTED, lw=1.5
            )
        )
        ax.text(i * cell + cell / 2, 1.8, f"P{i}", ha="center", va="center", color=MUTED, fontsize=11)
    for name, phys in MAPPING.items():
        start = (logical_x[name] + 1.0, 6.35)
        end = (phys * cell + cell / 2, 3.45)
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=14, color=INK, lw=1.2))
    ax.text(0, 0.9, "a slice of the physical pool (ids illustrative)", color=MUTED, fontsize=12)
    ax.text(
        0,
        -0.1,
        f"{blocks} x {block} = {blocks * block:,} slots; {empty} empty = {empty / tokens:.1%} of the request",
        color=INK,
        fontsize=13,
    )
    handles = [
        Rectangle((0, 0), 1, 1, facecolor=BLUE),
        Rectangle((0, 0), 1, 1, facecolor=GREY),
        Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=MUTED),
        Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=MUTED, hatch="//"),
    ]
    ax.legend(
        handles,
        ["this request", "other requests", "free block", "reserved, empty"],
        loc="upper left",
        bbox_to_anchor=(0.0, 0.085),
        ncol=4,
        handlelength=1.2,
        columnspacing=1.0,
        frameon=False,
        fontsize=12,
        labelcolor=INK,
    )
    fig.subplots_adjust(left=0.03, right=0.97, top=0.98, bottom=0.02)
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=200, facecolor="white")


if __name__ == "__main__":
    main()

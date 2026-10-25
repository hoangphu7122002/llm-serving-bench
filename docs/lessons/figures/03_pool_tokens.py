"""Figure for lesson 03: KV pool size in tokens on one L4 by configuration, against the peak use.

Writes 03_pool_tokens.png next to this script. Run: python 03_pool_tokens.py
"""

from pathlib import Path

import matplotlib.pyplot as plt

# KV pool in tokens, measured from SGLang server logs, all on 1 x L4.
# First three: feasibility spike, report Chapter 5 (52,311 / 77,171 / 154,343).
# Final configuration: run 29a server log, `#tokens: 200084` (run 24a logged 200,067, note 32 section 4).
# Three models on one L4: run 25c, docs/notes/26 and report Chapter 4 (28.8k = 28,800).
POOLS = {
    "bf16 weights,\nbf16 KV": 52_311,
    "FP8 weights,\nbf16 KV": 77_171,
    "FP8 weights,\nFP8 KV": 154_343,
    "final config\n(FP8, FP8)": 200_084,
    "3 models\nco-hosted": 28_800,
}
# Peak pool use at 225 users, run 24a: max token usage 0.11 of the pool, about 22k (docs/notes/32 section 4).
PEAK_USE = 22_000

BLUE, ORANGE, DARK = "#2a78d6", "#eb6834", "#0b3a75"
INK, MUTED = "#1f1f1f", "#55544f"


def main() -> None:
    plt.rcParams.update({"font.size": 15, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=200)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    rows = list(POOLS)
    for y, row in enumerate(rows):
        colour = ORANGE if "co-hosted" in row else BLUE
        ax.barh(y, POOLS[row] / 1000, height=0.62, color=colour)
        ax.text(POOLS[row] / 1000 + 3, y, f"{POOLS[row]:,}", ha="left", va="center", color=INK, fontsize=14)
    # Peak use as a dark segment inside the final-config bar only (a vertical line crossed every bar).
    final = rows.index(next(r for r in rows if r.startswith("final")))
    ax.barh(final, PEAK_USE / 1000, height=0.62, color=DARK)
    ax.text(
        2,
        len(rows) - 0.25,
        "dark segment: peak use at 225 users,\nabout 22,000 tokens (11 % of the final pool)",
        ha="left",
        va="top",
        color=INK,
        fontsize=12,
    )
    ax.set_yticks(range(len(rows)), rows, color=INK, fontsize=13)
    ax.invert_yaxis()
    ax.set_ylim(len(rows) + 0.75, -0.6)
    ax.set_xlim(0, 250)
    ax.set_xticks([0, 50, 100, 150, 200], ["0", "50k", "100k", "150k", "200k"], color=MUTED)
    ax.set_xlabel("KV pool, tokens (measured, server logs)", color=INK)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(axis="y", length=0)
    fig.subplots_adjust(left=0.24, right=0.98, top=0.97, bottom=0.14)
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=200, facecolor="white")


if __name__ == "__main__":
    main()

"""Tokens prefilled per request with a 1,000-token shared system prompt: none, hash blocks, radix tree.

Computed from round numbers. Writes 19_prefix_example.png. Run: python 19_prefix_example.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SYSTEM, QUESTION, BLOCK = 1000, 100, 16
full = SYSTEM // BLOCK * BLOCK          # 992 tokens in full blocks
LABELS = ["no cache", "hash blocks\n(16 tokens)", "radix tree\n(token level)"]
COMPUTED = [SYSTEM + QUESTION, SYSTEM - full + QUESTION, QUESTION]   # 1100, 108, 100
REUSED = [0, full, SYSTEM]


def main() -> None:
    plt.rcParams.update({"font.size": 12})
    fig, ax = plt.subplots(figsize=(7, 4), dpi=200)
    ax.bar(LABELS, COMPUTED, color="#2a78d6", label="prefilled (computed)")
    ax.bar(LABELS, REUSED, bottom=COMPUTED, color="#9a9a94", hatch="///", edgecolor="white",
           label="reused from cache")
    for i, c in enumerate(COMPUTED):
        ax.text(i, SYSTEM + QUESTION + 25, f"{c:,} prefilled", ha="center", fontsize=11)
    ax.set_ylim(0, 1300)
    ax.set_ylabel("tokens per request")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="center right", fontsize=10)
    fig.tight_layout()
    fig.savefig(Path(__file__).with_suffix(".png"))


if __name__ == "__main__":
    main()

"""Left: LLM standard attainment (seed 1, 225 users) against embedding sidecar rate. Right: time to index 51 M tokens.

Writes 24_embed_colocation.png next to this script. Run: python 24_embed_colocation.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RATES = ["0", "0.2", "1", "2", "20"]  # embedding calls per second on the LLM's GPU
ATTAIN = [0.889, 0.882, 0.870, 0.858, 0.462]  # seed 1, measured
INDEX_LABELS = ["one GPU,\nalone", "shared, 4 GPUs\n(1 call/s each)"]
INDEX_HOURS = [25 / 60, 7]  # about 25 min measured rate; about 7 h computed
COLORS = ["#2a78d6", "#eb6834"]
INK = "#1f1f1d"


def main() -> None:
    plt.rcParams.update({"font.size": 12})
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    ax = axes[0]
    bars = ax.bar(RATES, ATTAIN, color=[COLORS[0]] * 4 + [COLORS[1]], width=0.6)
    for b, v in zip(bars, ATTAIN):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", color=INK)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("embedding calls per second on the LLM's GPU")
    ax.set_title("LLM standard attainment (1 seed)")
    ax = axes[1]
    bars = ax.bar(INDEX_LABELS, INDEX_HOURS, color=COLORS, width=0.55)
    for b, v in zip(bars, INDEX_HOURS):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.1f} h", ha="center", color=INK)
    ax.set_ylim(0, 8)
    ax.set_title("Time to embed 51 M tokens (hours)")
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=150)


if __name__ == "__main__":
    main()

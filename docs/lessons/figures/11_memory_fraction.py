"""LLM share 0.75 vs 0.60 on a shared 22.5 GiB L4: reserve left after the pool, and KV pool size.

Writes 11_memory_fraction.png next to this script. Run: python 11_memory_fraction.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FREE_AT_START = 10.5  # GiB free when the LLM started (log of the failed attempt)
FRACTIONS = [0.75, 0.60]
RESERVE = [round((1 - f) * FREE_AT_START, 1) for f in FRACTIONS]  # computed: 2.6 and 4.2 GiB
POOL_K = [52, 28.8]  # KV pool in thousand tokens: 0.75 from the log (then OOM), 0.60 measured
COLORS = ["#eb6834", "#2a78d6"]
INK = "#1f1f1d"


def main() -> None:
    plt.rcParams.update({"font.size": 13})
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    labels = ["0.75\n(OOM at start)", "0.60\n(ran)"]
    for ax, vals, title, fmt in (
        (axes[0], RESERVE, "Reserve kept free (GiB, computed)", "{:.1f}"),
        (axes[1], POOL_K, "KV pool (thousand tokens)", "{:g}"),
    ):
        bars = ax.bar(labels, vals, color=COLORS, width=0.55)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v), ha="center", va="bottom", color=INK)
        ax.set_title(title, fontsize=12, color=INK)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_ylim(0, max(vals) * 1.2)
    fig.suptitle("LLM memory fraction on a shared L4: 0.60 trades 23k pool tokens for 1.6 GiB", fontsize=12)
    fig.tight_layout()
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=150, facecolor="white")


if __name__ == "__main__":
    main()

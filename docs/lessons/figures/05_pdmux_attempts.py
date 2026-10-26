"""GPU seconds each pdmux attempt ran after boot before it crashed.

Numbers from note 09 section 9 (validate 144 / 166 / 211 / 49 s), attempts in the order tried.
Writes 05_pdmux_attempts.png next to this script. Run: python 05_pdmux_attempts.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LABELS = ["8 groups,\nauto memory", "8 groups,\nmem 0.80", "4 groups,\nmem 0.65", "3 groups,\nmem 0.55"]
SECONDS = [144, 166, 211, 49]
FAILS = ["no KV cache", "out of memory", "index error", "index error"]
INK = "#1f1f1d"
MUTED = "#5f5f5a"


def main() -> None:
    plt.rcParams.update({"font.size": 12})
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    bars = ax.bar(LABELS, SECONDS, color="#2a78d6")
    for b, s, f in zip(bars, SECONDS, FAILS):
        ax.text(b.get_x() + b.get_width() / 2, s + 4, f"{s} s\n{f}", ha="center", color=INK, fontsize=11)
    ax.set_ylabel("seconds of GPU before crash")
    ax.set_ylim(0, 270)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title("SGLang pdmux on one L4: four attempts, four crashes", color=INK, fontsize=13)
    fig.tight_layout()
    fig.savefig(Path(__file__).with_suffix(".png"), facecolor="white")


if __name__ == "__main__":
    main()

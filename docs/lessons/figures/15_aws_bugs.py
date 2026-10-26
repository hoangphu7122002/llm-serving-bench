"""Two separate serverless endpoint checks: the batch race (laptop front, Modal pool) and the AWS overload gate.

Writes 15_aws_bugs.png next to this script. Run: python 15_aws_bugs.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK = "#1f1f1d"
RED = "#eb6834"
BLUE = "#2a78d6"


def main() -> None:
    plt.rcParams.update({"font.size": 12})
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))

    ax = axes[0]
    labels = ["race bug\n(after 30 min)", "fixed\n(done in 28 s)"]
    vals = [20, 200]
    bars = ax.bar(labels, vals, color=[RED, BLUE], width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v} of 200", ha="center", va="bottom", color=INK)
    ax.set_title("Batch tasks completed", fontsize=12, color=INK)
    ax.set_ylim(0, 240)

    ax = axes[1]
    ax.bar(["overload check\n(scale 1 to 2)"], [71], color=RED, width=0.4)
    ax.axhline(80, color=INK, linestyle="--", linewidth=1)
    ax.text(0.28, 81.5, "gate 80 %", color=INK, ha="right")
    ax.text(0, 71, "71 %", ha="center", va="bottom", color=INK)
    ax.set_title("Chats answered 200 during scale-up (of 193)", fontsize=12, color=INK)
    ax.set_ylim(0, 100)

    for a in axes:
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    fig.suptitle("A batch race lost 180 of 200 tasks; the AWS overload gate still missed", fontsize=12)
    fig.tight_layout()
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=150, facecolor="white")


if __name__ == "__main__":
    main()

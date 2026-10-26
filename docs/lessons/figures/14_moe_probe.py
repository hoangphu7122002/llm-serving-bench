"""Qwen3-30B-A3B FP8 on 2 x L4 (tensor parallel 2): standard attainment and TPOT by concurrency.

Writes 14_moe_probe.png next to this script. Run: python 14_moe_probe.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Source: docs/notes/23-moe.md, M1 result table (one seed, think time 0, 60 s per level).
C = [1, 4, 8, 16]
STANDARD = [0.960, 0.798, 0.673, 0.017]
TPOT_MS = [11.1, 23.0, 36.4, 85.3]
INK, MUTED, BLUE, ORANGE = "#1f1f1d", "#5f5f5a", "#2a78d6", "#eb6834"


def main() -> None:
    plt.rcParams.update({"font.size": 13})
    fig, ax = plt.subplots(figsize=(8, 5), dpi=200)
    x = range(len(C))
    ax.bar(x, STANDARD, 0.55, color=BLUE, edgecolor="white")
    for i, v in enumerate(STANDARD):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center", color=INK, fontsize=12)
    ax.axhline(0.90, color=INK, linestyle="--", linewidth=1.2)
    ax.text(3.45, 0.915, "pass line 0.90", ha="right", color=INK, fontsize=11)
    ax.set_xticks(list(x), [f"{c} streams" for c in C])
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("standard attainment (bars)", color=INK)
    ax2 = ax.twinx()
    ax2.plot(list(x), TPOT_MS, color=ORANGE, marker="o", linewidth=2)
    for i, v in enumerate(TPOT_MS):
        ax2.text(i + 0.08, v + 4, f"{v:g} ms", color=ORANGE, fontsize=11)
    ax2.set_ylim(0, 115)
    ax2.set_ylabel("median TPOT, ms (line)", color=ORANGE)
    ax.set_title("30B-A3B FP8, tensor parallel 2 on 2 x L4, one seed", loc="left", fontsize=14, color=INK)
    for a in (ax, ax2):
        a.spines["top"].set_visible(False)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(Path(__file__).with_suffix(".png"), facecolor="white")


if __name__ == "__main__":
    main()

"""Standard attainment against users for 2 x L4 and 4 x L4 layouts.

Writes 23_scaling_out.png next to this script. Run: python 23_scaling_out.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Source: CHANGELOG Steps 67, 84, 87 (one seed per point).
SERIES = {
    "2 x L4, round robin": ([400, 520, 800], [0.895, 0.921, 0.828], "#9a9a94", "s", ":"),
    "2 x L4, length-aware": ([400, 520, 800, 1100], [0.916, 0.951, 0.882, 0.709], "#1baf7a", "o", "-"),
    "4 x L4, 1 long + 3 short": ([800], [0.883], "#eb6834", "v", "-"),
    "4 x L4, 2 long + 2 short": ([800, 1200, 1500, 1800, 2400], [0.956, 0.925, 0.838, 0.844, 0.636], "#2a78d6", "^", "--"),
}
INK = "#1f1f1d"


def main() -> None:
    plt.rcParams.update({"font.size": 13})
    fig, ax = plt.subplots(figsize=(8, 5), dpi=200)
    for name, (xs, ys, color, marker, ls) in SERIES.items():
        ax.plot(xs, ys, color=color, marker=marker, linestyle=ls, linewidth=2, markersize=8, label=name)
    ax.axhline(0.90, color=INK, linewidth=1, linestyle="--")
    ax.text(2400, 0.91, "0.90 line", ha="right", color=INK, fontsize=11)
    ax.set_xlabel("Users")
    ax.set_ylabel("Standard-tier attainment")
    ax.set_ylim(0, 1.0)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", fontsize=11, frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(Path(__file__).with_suffix(".png"))


if __name__ == "__main__":
    main()

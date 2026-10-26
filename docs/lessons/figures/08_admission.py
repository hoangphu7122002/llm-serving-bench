"""Standard attainment at 1,500 users on 4 x L4: no cap, cap counted as failed, admitted only.

Writes 08_admission.png next to this script. Run: python 08_admission.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Source: docs/reports/results-slo-table.md rows 18h and 18n (one seed each, U=1500);
# docs/notes/16-two-gpu-design.md section 9.7 (458 of 3,069 requests rejected).
NO_CAP = 0.838
WITH_CAP = 0.751
N, REJECTED = 3069, 458
ADMITTED_ONLY = WITH_CAP * N / (N - REJECTED)  # computed: 2,305 passed of 2,611 admitted = 0.883
BAR = 0.888  # rule set before the run
PASS_LINE = 0.90
INK, MUTED = "#1f1f1d", "#5f5f5a"

BARS = [
    ("no cap", NO_CAP, "#2a78d6", ""),
    ("cap 12 / 16,\nrejects count as failed", WITH_CAP, "#eb6834", "///"),
    ("cap, admitted\nrequests only\n(computed)", ADMITTED_ONLY, "#9a9a94", ".."),
]


def main() -> None:
    plt.rcParams.update({"font.size": 13, "hatch.linewidth": 1.0, "hatch.color": "white"})
    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=200)
    for i, (label, v, color, hatch) in enumerate(BARS):
        ax.bar(i, v, 0.6, color=color, hatch=hatch, edgecolor="white", linewidth=1.5)
        ax.text(i, v + 0.015, f"{v:.3f}", ha="center", va="bottom", color=INK)
    ax.axhline(PASS_LINE, color=INK, linestyle="--", linewidth=1.2, label="pass line 0.90")
    ax.axhline(BAR, color=MUTED, linestyle=":", linewidth=1.4, label="bar to keep the idea 0.888")
    ax.set_xticks(range(len(BARS)), [b[0] for b in BARS])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("standard attainment", color=INK)
    ax.set_title("4 x L4, 1,500 users, one seed per bar", loc="left", fontsize=14, color=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#e4e4e0", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", frameon=False, fontsize=11, bbox_to_anchor=(0.5, -0.32), ncol=2)
    fig.tight_layout()
    fig.savefig(Path(__file__).with_suffix(".png"), facecolor="white")


if __name__ == "__main__":
    main()

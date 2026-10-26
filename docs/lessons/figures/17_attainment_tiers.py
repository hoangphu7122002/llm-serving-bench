"""Attainment per tier at 225 users on one L4 (3 seeds, mean +- sd) against the 0.90 pass line.

Writes 17_attainment_tiers.png next to this script. Run: python 17_attainment_tiers.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Source: docs/reports/results-slo-table.md (225 users, FP8, chunk 256, 3 seeds).
TIERS = ["strict", "standard", "relaxed"]
MEAN = [0.647, 0.906, 0.986]
SD = [0.008, 0.017, 0.012]
COLORS = ["#9a9a94", "#2a78d6", "#1baf7a"]
HATCH = ["///", "", ".."]

fig, ax = plt.subplots(figsize=(5.4, 3.4))
bars = ax.bar(TIERS, MEAN, yerr=SD, capsize=5, color=COLORS, edgecolor="black", linewidth=0.6)
for b, h in zip(bars, HATCH):
    b.set_hatch(h)
ax.axhline(0.90, color="black", linestyle="--", linewidth=1)
ax.text(2.45, 0.91, "pass 0.90", ha="right", va="bottom", fontsize=8)
for x, m, s in zip(range(3), MEAN, SD):
    ax.text(x, 0.03, f"{m:.3f}\nmean - sd {m - s:.3f}", ha="center", fontsize=8,
            color="white" if x == 0 else "black")
ax.set_ylim(0, 1.05)
ax.set_ylabel("attainment (share of requests)")
ax.set_title("225 users, one L4, 3 seeds", fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(Path(__file__).with_suffix(".png"), dpi=160)

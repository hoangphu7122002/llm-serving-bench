"""Standard attainment on 2 x L4: length-aware vs round robin (1 seed per point).

Writes 29_la_vs_rr.png next to this script.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

U = [400, 520, 800]
LA = [0.916, 0.951, 0.882]
RR = [0.895, 0.921, 0.828]
INK = "#1f1f1d"
fig, ax = plt.subplots(figsize=(7, 4.2), dpi=200)
ax.plot(U, LA, "o-", color="#1baf7a", lw=2, ms=8, label="length-aware (threshold 3,000)")
ax.plot(U, RR, "s:", color="#9a9a94", lw=2, ms=8, label="round robin")
ax.axhline(0.90, color=INK, ls="--", lw=1, label="pass line 0.90")
ax.set_xticks(U); ax.set_ylim(0.75, 1.0)
ax.set_xlabel("users", color=INK); ax.set_ylabel("standard attainment", color=INK)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.grid(axis="y", color="#e4e4e0"); ax.set_axisbelow(True)
ax.legend(frameon=False, loc="lower left")
fig.tight_layout()
fig.savefig(Path(__file__).with_suffix(".png"), facecolor="white")

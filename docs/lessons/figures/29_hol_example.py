"""Worked example: 1 long prefill (1.0 s) + 10 short (0.05 s each) on one queue vs split.

Writes 29_hol_example.png next to this script.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK = "#1f1f1d"
fig, axs = plt.subplots(2, 1, figsize=(8, 4.2), dpi=200, sharex=True)
# one queue
ax = axs[0]
ax.barh(0, 1.0, color="#eb6834", left=0)
for i in range(10):
    ax.barh(0, 0.05, left=1.0 + 0.05 * i, color="#2a78d6", edgecolor="white")
ax.set_title("One replica: shorts wait behind the long prefill (mean first token 1.275 s)", loc="left", fontsize=11, color=INK)
# split
ax = axs[1]
ax.barh(1, 1.0, color="#eb6834", left=0)
for i in range(10):
    ax.barh(0, 0.05, left=0.05 * i, color="#2a78d6", edgecolor="white")
ax.set_title("Two replicas: long on one, shorts on the other (mean 0.275 s)", loc="left", fontsize=11, color=INK)
ax.set_yticks([0, 1]); ax.set_yticklabels(["short GPU", "long GPU"])
axs[0].set_yticks([0]); axs[0].set_yticklabels(["one GPU"])
axs[1].set_xlabel("seconds from arrival (hypothetical round numbers)", color=INK)
for a in axs:
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(Path(__file__).with_suffix(".png"), facecolor="white")

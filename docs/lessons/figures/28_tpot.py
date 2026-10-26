"""Figure for lesson 28: measured TPOT p50 on one L4 at 4 and 8 requests in flight.

Writes 28_tpot.png next to this script. Run: python 28_tpot.py
"""
from pathlib import Path

import matplotlib.pyplot as plt

DATA = {"bf16": (38, 45), "FP8": (24, 27), "INT4 + FP8 KV": (15, 18)}  # ms, measured
plt.rcParams.update({"font.size": 13})
fig, ax = plt.subplots(figsize=(7, 3.8), dpi=200)
for i, (c, col) in enumerate(zip((4, 8), ("#2a78d6", "#eb6834"))):
    xs = [j + (i - 0.5) * 0.38 for j in range(3)]
    vals = [v[i] for v in DATA.values()]
    ax.bar(xs, vals, 0.36, color=col, label=f"{c} in flight")
    for x, v in zip(xs, vals):
        ax.text(x, v + 0.8, str(v), ha="center")
ax.set_xticks(range(3), list(DATA))
ax.set_ylabel("TPOT p50 (ms)")
ax.legend(frameon=False)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(Path(__file__).with_suffix(".png"))

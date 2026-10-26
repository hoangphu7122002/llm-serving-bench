"""Figure for lesson 22: KV pool size against peak use in three L4 runs.

Writes 22_pool_vs_peak.png next to this script. Run: python 22_pool_vs_peak.py
Pools from SGLang start-up logs: 200,084 (FP8, chunk 256), 52,311 (bf16 baseline), 28,800 (three models on one card).
Used: 11 % of 200,084 = 22,009 (peak, computed); 98 % of 28,800 = 28,224 (computed). bf16 baseline peak not recorded.
"""

from pathlib import Path

import matplotlib.pyplot as plt

ROWS = [
    ("FP8, LLM alone\n(225 users)", 200084, 22009, "peak 11 %"),
    ("bf16 baseline\n(16 users)", 52311, None, "peak not recorded"),
    ("FP8, three models\non one card", 28800, 28224, "98 % used, queue 11"),
]
INK, MUTED, BLUE, ORANGE = "#1f1f1f", "#55544f", "#2a78d6", "#eb6834"

plt.rcParams.update({"font.size": 14, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(figsize=(8, 3.8), dpi=200)
for y, (label, pool, used, note) in enumerate(ROWS):
    ax.barh(y, pool, height=0.5, color="#d9d8d4", edgecolor=MUTED)
    if used:
        ax.barh(y, used, height=0.5, color=ORANGE if used / pool > 0.5 else BLUE)
    ax.text(pool + 3000, y, f"{pool:,} tokens\n{note}", va="center", color=INK, fontsize=12)
ax.set_yticks(range(len(ROWS)), [r[0] for r in ROWS], color=INK)
ax.invert_yaxis()
ax.set_xlim(0, 290000)
ax.set_xlabel("KV pool, tokens (grey = pool, colour = used at peak)", color=INK)
ax.set_xticks([0, 100000, 200000], ["0", "100k", "200k"], color=MUTED)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.tick_params(axis="y", length=0)
fig.subplots_adjust(left=0.24, right=0.98, top=0.96, bottom=0.2)
fig.savefig(Path(__file__).with_suffix(".png"), dpi=200, facecolor="white")

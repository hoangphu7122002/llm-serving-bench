"""Figure for lesson 28: computed memory budget of a 4B model on a 24 GB card, three formats.

Writes 28_budget.png next to this script. Run: python 28_budget.py
"""
from pathlib import Path

import matplotlib.pyplot as plt

CARD, WORK = 24, 4  # GB, round numbers (assumed)
ROWS = [("bf16 weights\nbf16 KV", 8, 147456), ("FP8 weights\nFP8 KV", 4, 73728), ("INT4 weights\nFP8 KV", 2, 73728)]
plt.rcParams.update({"font.size": 13})
fig, ax = plt.subplots(figsize=(8, 3.8), dpi=200)
for y, (name, w, kv) in enumerate(ROWS):
    pool = CARD - WORK - w
    ax.barh(y, w, color="#2a78d6", edgecolor="white")
    ax.barh(y, WORK, left=w, color="#aaaaaa", edgecolor="white")
    ax.barh(y, pool, left=w + WORK, color="#eb6834", edgecolor="white")
    ax.text(w / 2, y, f"{w}", ha="center", va="center", color="white")
    ax.text(w + WORK + pool / 2, y, f"{pool} GB = {pool * 1e9 / kv / 1000:.0f}k tokens", ha="center", va="center", color="white")
ax.set_yticks(range(3), [r[0] for r in ROWS])
ax.invert_yaxis()
ax.set_xlabel("GB of a 24 GB card (blue weights, grey working memory, orange KV pool)")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(Path(__file__).with_suffix(".png"))

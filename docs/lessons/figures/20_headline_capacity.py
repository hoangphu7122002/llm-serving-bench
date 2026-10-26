"""Figure for lesson 20: users that passed the standard tier, by setup. Run: python 20_headline_capacity.py"""
from pathlib import Path
import matplotlib.pyplot as plt

# Highest measured level at or above the 0.90 line (see lesson text); users, standard tier.
LABELS = ["1 x L4\nfirst baseline\n(30 s think)", "1 x L4\nSGLang FP8\n(assistant mix)", "2 x L4\nlength-aware", "4 x L4\nlength-aware"]
USERS = [16, 225, 640, 1200]
fig, ax = plt.subplots(figsize=(7, 3.8), dpi=150)
bars = ax.bar(LABELS, USERS, color=["#8f8e89", "#2a78d6", "#2a78d6", "#2a78d6"])
for b, u in zip(bars, USERS):
    ax.text(b.get_x() + b.get_width() / 2, u + 20, f"{u:,}", ha="center", fontsize=10)
ax.set_ylabel("users at standard tier")
ax.spines[["top", "right"]].set_visible(False)
ax.set_ylim(0, 1400)
fig.tight_layout()
fig.savefig(Path(__file__).with_suffix(".png"))

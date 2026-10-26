"""Figure for lesson 16: users carried by one request in flight, (R + Z) / R, for three setups.

Writes 16_users_per_request.png next to this script. Run: python 16_users_per_request.py
Values are computed from measured R and the two think-time means (30 s, 351.5 s); the last bar is U / C = 225 / 2.
"""
from pathlib import Path

import matplotlib.pyplot as plt

cases = [("Z = 30 s\nR = 11 s", (11 + 30) / 11),
         ("Z = 351.5 s\nR = 11 s", (11 + 351.5) / 11),
         ("Z = 351.5 s\nR = 3.2 s", 225 / 2)]  # U / C at the 225-user edge, C = 2; R = 2 x 351.5 / 223 = 3.15 s
fig, ax = plt.subplots(figsize=(6, 3.4))
bars = ax.bar([c[0] for c in cases], [c[1] for c in cases], color=["#9aa5b1", "#4c78a8", "#2b4c7e"], width=0.55)
for b, (_, v) in zip(bars, cases):
    ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.1f}", ha="center", fontsize=10)
ax.set_ylabel("users per request in flight")
ax.set_ylim(0, 130)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(Path(__file__).with_suffix(".png"), dpi=160)

"""Cost per day of a simulated autoscaled L4 pool against a fixed 4 x L4 fleet, three load profiles.

Writes 26_serverless_cost.png next to this script. Run: python 26_serverless_cost.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Source: docs/CHANGELOG.md Step 164 (simulation at 0.80 USD per L4-hour): autoscale 42, 19, 21; static 4 x L4 77 USD per day.
PROFILES = ["weekday", "weekend", "spike"]
AUTOSCALE = [42, 19, 21]
STATIC = [77, 77, 77]

fig, ax = plt.subplots(figsize=(6.5, 3.6))
x = range(len(PROFILES))
w = 0.38
ax.bar([i - w / 2 for i in x], AUTOSCALE, w, color="#2a78d6", label="autoscale 1 / 2 / 4 replicas")
ax.bar([i + w / 2 for i in x], STATIC, w, color="#9a9a94", label="fixed 4 x L4, 24 h")
for i, (a, s) in enumerate(zip(AUTOSCALE, STATIC)):
    ax.text(i - w / 2, a + 1.5, f"{a}", ha="center")
    ax.text(i + w / 2, s + 1.5, f"{s}", ha="center")
ax.set_xticks(list(x))
ax.set_xticklabels(PROFILES)
ax.set_ylabel("USD per day (simulated, 0.80 USD per L4-hour)")
ax.set_ylim(0, 92)
ax.legend(frameon=False, loc="upper right")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(Path(__file__).with_suffix(".png"), dpi=150)

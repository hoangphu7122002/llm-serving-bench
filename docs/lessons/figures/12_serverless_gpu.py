"""Two serverless GPU numbers: cold start with and without a memory snapshot, and how long
a container really lives after its idle window.

Writes 12_serverless_gpu.png next to this script. Run: python 12_serverless_gpu.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Source: docs/CHANGELOG.md Step 144 (cold start, one L4) and Step 122 (scale-down window, CPU probe).
COLD = [("first start\n(writes snapshot)", 291), ("restore 1", 26), ("restore 2", 14)]  # seconds, measured
WINDOW = [60, 300, 600, 1200]  # configured idle window, s
GONE = [126, 354, 662, 1268]  # container gone after, s (measured)

fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.6))
bars = a.bar([c[0] for c in COLD], [c[1] for c in COLD], color=["#9a9a94", "#2a78d6", "#2a78d6"])
for bar, (_, v) in zip(bars, COLD):
    a.text(bar.get_x() + bar.get_width() / 2, v + 5, f"{v} s", ha="center")
a.set_ylabel("seconds until healthy")
a.set_title("Cold start, one L4 (SGLang)")
a.set_ylim(0, 340)

x = range(len(WINDOW))
w = 0.38
b.bar([i - w / 2 for i in x], WINDOW, w, color="#9a9a94", label="idle window set")
b.bar([i + w / 2 for i in x], GONE, w, color="#eb6834", label="container gone after")
for i, (s, g) in enumerate(zip(WINDOW, GONE)):
    b.text(i + w / 2, g + 15, f"+{g - s}", ha="center", fontsize=9)
b.set_xticks(list(x))
b.set_xticklabels([f"{s} s" for s in WINDOW])
b.set_title("Scale-down: window plus 54-68 s")
b.legend(frameon=False, loc="upper left")
for ax in (a, b):
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(Path(__file__).with_suffix(".png"), dpi=150)

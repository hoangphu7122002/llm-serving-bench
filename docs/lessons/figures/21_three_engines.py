"""Standard-tier attainment of vLLM, SGLang and TRT-LLM: one L40S (left) and one L4 (right), 1 seed each.

Writes 21_three_engines.png next to this script. Run: python 21_three_engines.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Source: docs/reports/results-slo-table.md and CHANGELOG (TRT-LLM at budget 2,048).
L40S_U = [450, 900, 1350, 1518, 1687]
L40S = {
    "vLLM": [1.000, 0.998, 0.985, 0.959, 0.883],
    "SGLang": [1.000, 0.999, 0.982, 0.849, 0.733],
    "TRT-LLM": [0.79, 0.96, 0.950, 0.933, 0.891],  # 450/900: CHANGELOG Step 167 run 30d
}
L4_U = [150, 225, 600, 750, 900]
L4 = {
    "vLLM": [0.901, 0.953, 0.706, 0.367, 0.037],
    "SGLang": [0.898, 0.956, 0.521, 0.140, 0.009],
}
STYLE = {"vLLM": ("#2a78d6", "o", "-"), "SGLang": ("#e0742a", "s", "--"), "TRT-LLM": ("#1baf7a", "^", ":")}

fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.5))
for ax, xs, data, title in ((axes[0], L40S_U, L40S, "one L40S"), (axes[1], L4_U, L4, "one L4")):
    for name, ys in data.items():
        c, m, ls = STYLE[name]
        pts = [(x, y) for x, y in zip(xs, ys) if y is not None]
        ax.plot(*zip(*pts), color=c, marker=m, linestyle=ls, label=name)
    ax.axhline(0.90, color="black", linestyle="--", linewidth=1)
    ax.text(xs[-1], 0.91, "pass 0.90", ha="right", va="bottom", fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("users")
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("standard-tier attainment")
axes[0].legend(fontsize=8, loc="lower left")
fig.tight_layout()
out = Path(__file__).with_suffix(".png")
fig.savefig(out, dpi=150)
print(out)

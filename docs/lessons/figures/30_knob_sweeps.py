"""Figure for lesson 30: two knob sweeps, standard attainment, with the noise band.

Writes 30_knob_sweeps.png next to this script. Values measured, 1 seed each.
Left: SGLang prefill chunk size on one L4, U = 450 (default, 256, 512, 1024).
Right: TRT-LLM token budget on one L40S, U = 1,518 (256, 2048).
The grey band is +-0.03 around the reference bar (our noise rule).
"""
from pathlib import Path

import matplotlib.pyplot as plt

panels = [("Chunk size, one L4, 450 users", ["default", "256", "512", "1024"], [0.82, 0.84, 0.80, 0.82], 0.84),
          ("Token budget, one L40S, 1,518 users", ["256", "2048"], [0.001, 0.933], 0.933)]
fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), gridspec_kw={"width_ratios": [4, 2.4]})
for ax, (title, labels, vals, ref) in zip(axes, panels):
    ax.axhspan(ref - 0.03, ref + 0.03, color="#d9dde2", zorder=0)
    bars = ax.bar(labels, vals, color="#4c78a8", width=0.55, zorder=2)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.3g}", ha="center", fontsize=9)
    ax.set_title(title, fontsize=10)
    ax.set_ylim(0, 1.1)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("standard attainment")
fig.tight_layout()
fig.savefig(Path(__file__).with_suffix(".png"), dpi=160)

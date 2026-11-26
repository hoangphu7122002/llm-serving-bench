"""Prefix hit rate and standard attainment, baseline vs 64 GiB host KV offload, one L4.

Writes 10_offload_hit_rate.png next to this script. Run: python 10_offload_hit_rate.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Source: docs/CHANGELOG.md Steps 169 and 170 (one seed each, noise 0.02 to 0.05).
USERS = ["320 users", "520 users"]
HIT = {"baseline": [0.233, 0.162], "offload 64 GiB": [0.348, 0.289]}
STD = {"baseline": [0.904, 0.783], "offload 64 GiB": [0.915, 0.799]}
COL = {"baseline": "#9a9a94", "offload 64 GiB": "#2a78d6"}
HATCH = {"baseline": "///", "offload 64 GiB": ""}


def panel(ax, data, title):
    w = 0.36
    for i, (name, vals) in enumerate(data.items()):
        xs = [x + (i - 0.5) * w for x in range(2)]
        bars = ax.bar(xs, vals, w, color=COL[name], hatch=HATCH[name], label=name,
                      edgecolor="white")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + w / 2, v + 0.015, f"{v:.3f}", ha="center", fontsize=11)
    ax.set_xticks(range(2), USERS)
    ax.set_ylim(0, 1.05)
    ax.set_title(title, fontsize=13)
    ax.spines[["top", "right"]].set_visible(False)


def main() -> None:
    plt.rcParams.update({"font.size": 12, "hatch.linewidth": 1.0, "hatch.color": "white"})
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 4.4), dpi=200)
    panel(a, HIT, "Prefix hit rate (+0.115, +0.127)")
    panel(b, STD, "Standard attainment (+0.011, +0.016)")
    b.axhline(0.90, color="#1f1f1d", ls="--", lw=1)
    a.legend(frameon=False, loc="upper right", fontsize=10)
    fig.tight_layout()
    fig.savefig(Path(__file__).with_suffix(".png"))


if __name__ == "__main__":
    main()

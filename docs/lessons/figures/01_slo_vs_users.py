"""Figure for lesson 01: SLO attainment against users on one L4, two workloads side by side.

Writes 01_slo_vs_users.png next to this script. Run: python 01_slo_vs_users.py
The two panels have different x scales on purpose: the workloads and think times differ.
"""

from pathlib import Path

import matplotlib.pyplot as plt

# Left panel. bf16 baseline, synthetic load (1,000 prompt / 250 output tokens, think time 30 s), 1 seed.
# Source: results/g2-baseline-qwen3-4b/20260927-151950/levels/U=*.json, attainment rounded to 3 decimals.
BASELINE = {
    "users": [1, 16, 17, 18, 20, 24, 28, 30, 32],
    "strict": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "standard": [1.0, 0.966, 0.699, 0.554, 0.383, 0.414, 0.354, 0.26, 0.233],
    "relaxed": [1.0, 1.0, 1.0, 1.0, 0.969, 0.981, 0.948, 0.897, 0.84],
}

# Right panel. FP8 weights + FP8 KV, chunk 256, FlashInfer, mixed chunks; assistant mix, think time
# mean 351.5 s. Source: docs/reports/results-slo-table.md rows 8a (U 150, 600, 750, 900; 1 seed),
# 24a (U 225; 3 seeds) and 12a (U 260, 560; 3 seeds). sd is 0 for 1-seed points.
FINAL = {
    "users": [150, 225, 260, 560, 600, 750, 900],
    "seeds": [1, 3, 3, 3, 1, 1, 1],
    "strict": [0.752, 0.647, 0.599, 0.186, 0.198, 0.045, 0.001],
    "strict_sd": [0, 0.008, 0.009, 0.056, 0, 0, 0],
    "standard": [0.898, 0.906, 0.886, 0.506, 0.521, 0.140, 0.009],
    "standard_sd": [0, 0.017, 0.021, 0.149, 0, 0, 0],
    "relaxed": [0.952, 0.986, 0.973, 0.804, 0.872, 0.327, 0.042],
    "relaxed_sd": [0, 0.012, 0.020, 0.125, 0, 0, 0],
}

# Fixed categorical order, validated colour-blind-safe for three series; marker shape repeats identity.
TIERS = [("relaxed", "#1baf7a", "s"), ("standard", "#2a78d6", "o"), ("strict", "#eb6834", "^")]
INK = "#1f1f1f"
MUTED = "#55544f"
GRID = "#e4e3df"


def style(ax, title: str) -> None:
    ax.set_facecolor("white")
    ax.axhline(0.90, color=INK, linestyle="--", linewidth=1.2)
    ax.set_ylim(-0.03, 1.05)
    ax.set_title(title, color=INK, fontsize=13, loc="left")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    ax.set_xlabel("users", color=INK)


def main() -> None:
    plt.rcParams.update({"font.size": 14, "font.family": "DejaVu Sans"})
    fig, (left, right) = plt.subplots(1, 2, figsize=(8, 4.6), dpi=200, sharey=True)
    fig.patch.set_facecolor("white")

    for tier, colour, marker in TIERS:
        left.plot(BASELINE["users"], BASELINE[tier], color=colour, marker=marker, markersize=7, linewidth=2)
        right.plot(FINAL["users"], FINAL[tier], color=colour, linewidth=2, label=tier)
        for u, v, sd, n in zip(FINAL["users"], FINAL[tier], FINAL[f"{tier}_sd"], FINAL["seeds"], strict=True):
            face = colour if n == 3 else "white"
            right.errorbar(
                u,
                v,
                yerr=sd or None,
                fmt=marker,
                markersize=7,
                color=colour,
                mfc=face,
                capsize=3,
                linewidth=1.5,
            )

    style(left, "bf16, synthetic, think 30 s")
    style(right, "FP8, assistant mix, think mean 351.5 s")
    left.set_xlim(0, 34)
    right.set_xlim(100, 950)
    left.set_ylabel("SLO attainment", color=INK)
    left.annotate(
        "16", xy=(16, 0.966), xytext=(9, 0.72), color=INK, arrowprops={"arrowstyle": "-", "color": MUTED}
    )
    right.annotate(
        "225", xy=(225, 0.906), xytext=(330, 0.97), color=INK, arrowprops={"arrowstyle": "-", "color": MUTED}
    )
    right.text(940, 0.915, "pass line 0.90", ha="right", va="bottom", color=INK, fontsize=11)

    handles = [plt.Line2D([], [], color=c, marker=m, markersize=7, linewidth=2) for _t, c, m in TIERS]
    labels = [t for t, _c, _m in TIERS]
    handles.append(plt.Line2D([], [], marker="o", color=MUTED, mfc=MUTED, linestyle=""))
    labels.append("3 seeds, mean ± sd")
    handles.append(plt.Line2D([], [], marker="o", color=MUTED, mfc="white", linestyle=""))
    labels.append("1 seed")
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=12, labelcolor=INK)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.92, bottom=0.3, wspace=0.08)
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=200, facecolor="white")


if __name__ == "__main__":
    main()

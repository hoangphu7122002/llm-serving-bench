"""Standard attainment on one L40S: TRT-LLM at budget 256 and 2,048 against SGLang and vLLM.

Writes 02_attainment.png next to this script. Run: python 02_attainment.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Source: docs/CHANGELOG.md Step 167 (runs 30a and 30e, one seed each; 30e uses seed 0, the same
# request stream as the SGLang and vLLM runs). Standard-tier attainment. None = not run.
USERS = [1350, 1518, 1687]
ATTAINMENT = {
    "TRT-LLM, budget 256": [0.001, 0.001, None],  # run 30a
    "TRT-LLM, budget 2,048": [0.950, 0.933, 0.891],  # run 30e
    "SGLang, chunk 256": [0.982, 0.849, 0.733],
    "vLLM, budget 256": [0.985, 0.959, 0.883],
}
PASS_LINE = 0.90  # a load level passes when at least 0.90 of requests meet the SLO

# Okabe-Ito style, colour-blind-safe; the failing config is muted gray with a hatch.
STYLE = {
    "TRT-LLM, budget 256": dict(color="#9a9a94", hatch="///"),
    "TRT-LLM, budget 2,048": dict(color="#2a78d6", hatch=""),
    "SGLang, chunk 256": dict(color="#eb6834", hatch=".."),
    "vLLM, budget 256": dict(color="#1baf7a", hatch="\\\\"),
}
INK = "#1f1f1d"
MUTED = "#5f5f5a"


def main() -> None:
    plt.rcParams.update({"font.size": 13, "hatch.linewidth": 1.0, "hatch.color": "white"})
    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=200)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    n = len(ATTAINMENT)
    width = 0.2
    for i, (name, values) in enumerate(ATTAINMENT.items()):
        for j, v in enumerate(values):
            x = j + (i - (n - 1) / 2) * width
            if v is None:
                ax.text(x, 0.02, "not run", rotation=90, ha="center", va="bottom", fontsize=10, color=MUTED)
                continue
            ax.bar(
                x,
                max(v, 0.006),
                width * 0.92,
                label=name if j == 0 else None,
                edgecolor="white",
                linewidth=1.5,
                **STYLE[name],
            )
            ax.text(
                x,
                max(v, 0.006) + 0.015,
                f"{v:.3f}",
                rotation=90,
                ha="center",
                va="bottom",
                fontsize=10,
                color=INK,
                zorder=4,
                # white box keeps labels readable where they cross the pass line (0.849, 0.883)
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6),
            )

    ax.axhline(
        PASS_LINE, color=INK, linestyle="--", linewidth=1.2, label=f"pass line {PASS_LINE:.2f}", zorder=3
    )

    ax.set_xticks(range(len(USERS)), [f"{u:,} users" for u in USERS])
    ax.set_ylim(0, 1.18)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("standard attainment", color=INK)
    ax.set_title("One L40S, one seed per bar", loc="left", fontsize=14, color=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=INK)
    ax.grid(axis="y", color="#e4e4e0", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False, fontsize=11)

    fig.tight_layout()
    fig.savefig(Path(__file__).with_suffix(".png"), facecolor="white")


if __name__ == "__main__":
    main()

"""Prefill throughput and standard attainment for a text model and its vision-language sibling.

Writes 09_vlm_prefill.png next to this script. Run: python 09_vlm_prefill.py
All numbers are measured (note 26, results-slo-table); attainment at 225 users on one L4.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK = "#1f1f1d"
MUTED = "#5f5f5a"
BLUE = "#2a78d6"
ORANGE = "#eb6834"

PREFILL = {"Qwen3-4B": 5006, "Qwen3-VL-4B": 3263}  # tokens/s, median of batches >= 250 new tokens
ATTAIN = [  # (label, value, colour); the last two are seed 1 only
    ("Qwen3-4B\nSGLang", 0.906, BLUE),
    ("Qwen3-VL\nSGLang", 0.664, ORANGE),
    ("Qwen3-VL\nSGLang\n(seed 1)", 0.605, ORANGE),
    ("Qwen3-VL\nvLLM\n(seed 1)", 0.888, BLUE),
]


def style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=INK)


def main() -> None:
    plt.rcParams.update({"font.size": 12})
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.6), dpi=200, width_ratios=[1, 1.7])
    fig.patch.set_facecolor("white")

    a.bar(list(PREFILL), list(PREFILL.values()), color=[BLUE, ORANGE], width=0.55)
    for i, v in enumerate(PREFILL.values()):
        a.text(i, v + 80, f"{v:,}", ha="center", color=INK)
    a.set_ylim(0, 6000)
    a.set_ylabel("prefill tokens per second", color=INK)
    a.set_title("Prefill, SGLang (-35%)", loc="left", fontsize=13, color=INK)
    style(a)

    xs = range(len(ATTAIN))
    b.bar(xs, [v for _, v, _ in ATTAIN], color=[c for *_, c in ATTAIN], width=0.6)
    for i, (_, v, _) in enumerate(ATTAIN):
        b.text(i, v + 0.015, f"{v:.3f}", ha="center", color=INK)
    b.axhline(0.90, color=MUTED, linestyle="--", linewidth=1)
    b.text(1.5, 0.915, "pass 0.90", ha="center", color=MUTED, fontsize=10)
    b.set_xticks(list(xs), [l for l, _, _ in ATTAIN], fontsize=10)
    b.set_ylim(0, 1.08)
    b.set_ylabel("standard attainment", color=INK)
    b.set_title("Text-only requests, 225 users, one L4", loc="left", fontsize=13, color=INK)
    style(b)

    fig.tight_layout(w_pad=2.5)
    fig.savefig(Path(__file__).with_suffix(".png"), facecolor="white")


if __name__ == "__main__":
    main()

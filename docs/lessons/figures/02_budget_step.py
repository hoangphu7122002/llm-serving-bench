"""One scheduler step at token budget 256 and 2,048, and the steps a 6,000-token prompt waits.

Writes 02_budget_step.png next to this script. Run: python 02_budget_step.py
"""

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Assumed round numbers for the worked example (not measured): 56 requests decoding,
# one 6,000-token prompt waiting. Decode tokens are scheduled first (TRT-LLM docs, note 22 section 1).
DECODING = 56
PROMPT = 6000
BUDGETS = [256, 2048]

# Computed from the assumptions above.
PREFILL = {b: b - DECODING for b in BUDGETS}  # 200 and 1,992 prompt tokens per step
STEPS = {b: math.ceil(PROMPT / PREFILL[b]) for b in BUDGETS}  # 30 and 4 steps before the first token

DECODE_COLOR = "#eb6834"
PREFILL_COLOR = "#2a78d6"
INK = "#1f1f1d"
MUTED = "#5f5f5a"


def style(ax) -> None:
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=INK)


def main() -> None:
    plt.rcParams.update({"font.size": 13, "hatch.color": "white", "hatch.linewidth": 1.0})
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 6.4), dpi=200, height_ratios=[1.1, 1])
    fig.patch.set_facecolor("white")

    labels = [f"budget {b:,}" for b in BUDGETS]
    y = [1, 0]
    top.barh(
        y, [DECODING] * 2, color=DECODE_COLOR, hatch="//", edgecolor="white", linewidth=1.5, label="decode"
    )
    top.barh(
        y,
        [PREFILL[b] for b in BUDGETS],
        left=[DECODING] * 2,
        color=PREFILL_COLOR,
        edgecolor="white",
        linewidth=1.5,
        label="prompt chunk",
    )
    for yi, b in zip(y, BUDGETS, strict=True):
        label = f"{DECODING} decode + {PREFILL[b]:,} prompt"
        if b > 1000:  # long bar: label inside, white on blue
            top.text(DECODING + 60, yi, label, va="center", fontsize=12, color="white")
        else:
            top.text(b + 40, yi, label, va="center", fontsize=12, color=INK)
    top.set_yticks(y, labels)
    top.set_xlim(0, 2200)
    top.set_xlabel("tokens in one step", color=INK)
    top.set_title(f"One step with {DECODING} requests decoding (assumed)", loc="left", fontsize=14, color=INK)
    top.legend(loc="upper right", frameon=False, fontsize=11)
    style(top)

    bottom.barh(y, [STEPS[b] for b in BUDGETS], color=PREFILL_COLOR, edgecolor="white", linewidth=1.5)
    for yi, b in zip(y, BUDGETS, strict=True):
        bottom.text(STEPS[b] + 0.5, yi, f"{STEPS[b]} steps", va="center", fontsize=12, color=INK)
    bottom.set_yticks(y, labels)
    bottom.set_xlim(0, 36)
    bottom.set_xlabel("steps before the first token", color=INK)
    bottom.set_title(
        f"Steps to read a {PROMPT:,}-token prompt (computed)", loc="left", fontsize=14, color=INK
    )
    style(bottom)

    fig.tight_layout(h_pad=2.0)
    fig.savefig(Path(__file__).with_suffix(".png"), facecolor="white")


if __name__ == "__main__":
    main()

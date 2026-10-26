"""Figure for lesson 18: measured effect of the prefill chunk size on one L4 at 450 users.

Writes 18_chunk_effect.png next to this script. Run: python 18_chunk_effect.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Measured, SGLang 0.5.20, Qwen3-4B FP8, 1 x L4, U = 450, 10 min, 1 seed each
# (docs/notes/07-gpu-session-4-quant-cache.md sections 7 to 9; CHANGELOG Steps 31 and 33).
LABELS = ["default", "256", "512", "1024"]
GAP_P90_MS = [617, 104, 120, 196]  # longest gap between two tokens of a request, p90
TPOT_MISS = [13, 5, 13, 14]  # % of requests over 50 ms TPOT
TTFT_MISS = [6, 13, 12, 9]  # % of requests over the TTFT limit
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#8a8984"
INK = "#1f1f1d"


def main() -> None:
    plt.rcParams.update({"font.size": 12})
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 4.4), dpi=200)
    x = range(len(LABELS))
    a.bar(x, GAP_P90_MS, color=GREY, edgecolor="white")
    for i, v in enumerate(GAP_P90_MS):
        a.text(i, v + 12, f"{v}", ha="center", color=INK)
    a.set_title("Longest gap, p90 (ms)", loc="left", fontsize=13)
    w = 0.38
    b.bar([i - w / 2 for i in x], TPOT_MISS, w, color=ORANGE, hatch="//", edgecolor="white", label="TPOT misses")
    b.bar([i + w / 2 for i in x], TTFT_MISS, w, color=BLUE, edgecolor="white", label="TTFT misses")
    for i in x:
        b.text(i - w / 2, TPOT_MISS[i] + 0.3, f"{TPOT_MISS[i]}", ha="center", fontsize=11)
        b.text(i + w / 2, TTFT_MISS[i] + 0.3, f"{TTFT_MISS[i]}", ha="center", fontsize=11)
    b.set_title("Requests missing the target (%)", loc="left", fontsize=13)
    b.legend(frameon=False, loc="upper center", ncol=2, fontsize=10)
    b.set_ylim(0, 18)
    for ax in (a, b):
        ax.set_xticks(list(x), LABELS)
        ax.set_xlabel("prefill chunk size (tokens)")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(Path(__file__).with_suffix(".png"), facecolor="white")


if __name__ == "__main__":
    main()

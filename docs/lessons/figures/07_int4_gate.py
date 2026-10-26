"""Perplexity change against the bf16 reference: FP8 vs INT4 weights, with the bf16 repeat-run noise.

Writes 07_int4_gate.png next to this script. Run: python 07_int4_gate.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Source: docs/notes/07-gpu-session-4-quant-cache.md section 2 (one L4, n = 50 per kind).
CLASSES = ["chat", "rag", "code"]
FP8 = [0.1, 0.3, 0.8]  # % perplexity change vs bf16
INT4 = [10.9, 5.3, 5.3]
NOISE = 0.1  # bf16 against bf16, +/- %
INK = "#1f1f1d"


def main() -> None:
    plt.rcParams.update({"font.size": 13, "hatch.linewidth": 1.0})
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=200)
    x = range(len(CLASSES))
    w = 0.36
    b1 = ax.bar([i - w / 2 for i in x], FP8, w, color="#2a78d6", label="FP8 weights + KV")
    b2 = ax.bar([i + w / 2 for i in x], INT4, w, color="#eb6834", hatch="..", label="INT4 weights, FP8 KV")
    ax.axhspan(-NOISE, NOISE, color="#9a9a94", alpha=0.5, label="bf16 repeat-run noise (0.1 %)")
    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.2, f"+{r.get_height():.1f}",
                    ha="center", color=INK, fontsize=12)
    ax.set_xticks(list(x), CLASSES)
    ax.set_ylabel("perplexity change vs bf16 (%)")
    ax.set_ylim(0, 13)
    ax.legend(frameon=False, loc="upper right")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(Path(__file__).with_suffix(".png"))


if __name__ == "__main__":
    main()

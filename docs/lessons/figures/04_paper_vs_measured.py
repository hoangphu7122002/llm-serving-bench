"""Standard-tier users on one L4 (FP8): paper model, two calibration steps, simulator, measured.

Writes 04_paper_vs_measured.png next to this script. Run: python 04_paper_vs_measured.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Source: docs/notes/12-paper-model-vs-measured.md section 3 and 2 (CHANGELOG Step 55).
STEPS = [
    ("Paper model (datasheet, Little's law)", 5301, "#9a9a94", ""),
    ("+ prefill at 17 % of peak, +7.8 ms per step", 3918, "#2a78d6", ""),
    ("+ prefill alone fills the GPU", 897, "#2a78d6", ""),
    ("+ head-of-line wait, chunk interleave (simulator)", 159, "#eb6834", ""),
]
MEASURED = (260, 320)  # highest passing users, SGLang / vLLM
INK = "#1f1f1d"
MUTED = "#5f5f5a"


def main() -> None:
    plt.rcParams.update({"font.size": 12})
    fig, ax = plt.subplots(figsize=(8.5, 4.6), dpi=200)
    labels = [s[0] for s in STEPS] + ["Measured (SGLang, vLLM)"]
    y = list(range(len(labels)))[::-1]
    for yi, (name, v, c, h) in zip(y, STEPS):
        ax.barh(yi, v, color=c, hatch=h, height=0.6)
        ax.text(v * 1.08, yi, f"{v:,}", va="center", color=INK)
    ax.barh(y[-1], MEASURED[1], color="#1baf7a", height=0.6, hatch="//", edgecolor="white")
    ax.barh(y[-1], MEASURED[0], color="#1baf7a", height=0.6, edgecolor="white")
    ax.text(MEASURED[1] * 1.08, y[-1], "260 to 320", va="center", color=INK)
    ax.set_xscale("log")
    ax.set_xlim(50, 12000)
    ax.set_yticks(y, labels)
    ax.set_xlabel("users at the standard tier, one L4, FP8 (log scale)", color=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x", color="#e4e4e0", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(Path(__file__).with_suffix(".png"), facecolor="white")


if __name__ == "__main__":
    main()

"""Figure for lesson 03: KV cache bytes per token of Qwen3-4B, bf16 against FP8, split into K and V.

Writes 03_kv_bytes.png next to this script. Run: python 03_kv_bytes.py
"""

from pathlib import Path

import matplotlib.pyplot as plt

# Computed from the Qwen3-4B config (36 layers, 8 KV heads, head dim 128), as in report Chapter 4
# and docs/notes/41: bytes per token = 2 (K and V) x 36 x 8 x 128 x bytes per element.
MODEL = {"layers": 36, "kv_heads": 8, "head_dim": 128}
DTYPES = {"bf16 cache": 2, "FP8 cache": 1}  # bytes per element
REQUEST_TOKENS = 2_100  # mean request: 2,004 prompt + 96 answer (report Chapter 4)

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED = "#1f1f1f", "#55544f"


def kib_per_tensor(bytes_per_elem: int) -> float:
    """K alone (or V alone), all layers and KV heads, in KiB."""
    return MODEL["layers"] * MODEL["kv_heads"] * MODEL["head_dim"] * bytes_per_elem / 1024


def main() -> None:
    plt.rcParams.update({"font.size": 15, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(8, 3.9), dpi=200)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    rows = list(DTYPES)
    for y, row in enumerate(rows):
        half = kib_per_tensor(DTYPES[row])
        ax.barh(y, half, left=0, height=0.6, color=BLUE, edgecolor="white", linewidth=2)
        ax.barh(y, half, left=half, height=0.6, color=ORANGE, edgecolor="white", linewidth=2)
        ax.text(half / 2, y, f"K {half:.0f}", ha="center", va="center", color="white", fontsize=15)
        ax.text(half * 1.5, y, f"V {half:.0f}", ha="center", va="center", color="white", fontsize=15)
        total = 2 * half
        mb = REQUEST_TOKENS * total * 1024 / 1e6
        ax.text(total + 3, y - 0.1, f"{total:.0f} KiB", ha="left", va="center", color=INK, fontsize=15)
        ax.text(
            total + 3,
            y + 0.22,
            f"{REQUEST_TOKENS:,} tokens: {mb:.0f} MB",
            ha="left",
            va="center",
            color=MUTED,
            fontsize=12,
        )
    ax.set_yticks(range(len(rows)), rows, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 215)
    ax.set_xticks([0, 36, 72, 108, 144], ["0", "36", "72", "108", "144"], color=MUTED)
    ax.set_xlabel("KiB per token (computed)", color=INK)
    ax.set_title(
        "2 (K, V) x 36 layers x 8 KV heads x 128 dims x bytes", fontsize=13, color=MUTED, loc="left", pad=10
    )
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(axis="y", length=0)
    fig.subplots_adjust(left=0.2, right=0.98, top=0.86, bottom=0.2)
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=200, facecolor="white")


if __name__ == "__main__":
    main()

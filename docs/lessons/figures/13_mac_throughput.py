"""Aggregate decode throughput of llama-server on an M1 Pro 16 GB (Qwen3-4B Q4_K_M).

Writes 13_mac_throughput.png next to this script. Run: python 13_mac_throughput.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Source: docs/notes/39-mac-llamacpp-bench.md results table, one run per cell.
C = [1, 2, 4, 8]
TOKS = {"--parallel 8": [29.0, 31.3, 55.4, 62.7], "--parallel 4": [33.2, 37.3, 56.7, 57.8]}
STYLE = {
    "--parallel 8": dict(color="#2a78d6", marker="o", linestyle="-"),
    "--parallel 4": dict(color="#eb6834", marker="s", linestyle="--"),
}
INK = "#1f1f1d"
MUTED = "#5f5f5a"


def main() -> None:
    plt.rcParams.update({"font.size": 13})
    fig, ax = plt.subplots(figsize=(8, 5), dpi=200)
    for name, ys in TOKS.items():
        ax.plot(C, ys, label=name, linewidth=2, markersize=7, **STYLE[name])
        for x, y in zip(C, ys):
            dy = 2.5 if name == "--parallel 8" else -5.5
            ax.text(x, y + dy, f"{y:.1f}", ha="center", fontsize=10, color=STYLE[name]["color"])
    ax.set_xscale("log", base=2)
    ax.set_xticks(C, [str(c) for c in C])
    ax.set_xlabel("requests in flight (C)", color=INK)
    ax.set_ylabel("total output tokens per second", color=INK)
    ax.set_ylim(0, 75)
    ax.set_title("llama.cpp on an M1 Pro: about 2x one stream, then flat", loc="left", fontsize=14, color=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#e4e4e0", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(Path(__file__).with_suffix(".png"), facecolor="white")


if __name__ == "__main__":
    main()

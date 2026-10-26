"""Standard attainment on 2 x L4: length-aware routing against prefill/decode disaggregation.

Writes 06_pd_vs_length_aware.png next to this script. Run: python 06_pd_vs_length_aware.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Source: docs/notes/16-two-gpu-design.md section 8 (CHANGELOG Steps 67, 70, 73); one seed per point.
USERS = [400, 520, 800, 1100]
SERIES = {
    "Length-aware, 2 replicas": ([0.916, 0.951, 0.882, 0.709], "#1baf7a", "o", "-"),
    "Round robin, 2 replicas": ([0.895, 0.921, 0.828, None], "#9a9a94", "s", ":"),
    "PD, prefill chunk 2,048": ([0.736, 0.617, 0.0, 0.0], "#2a78d6", "^", "--"),
    "PD, prefill chunk 256": ([0.569, 0.243, 0.0, 0.0], "#eb6834", "v", "-."),
}
INK, MUTED = "#1f1f1d", "#5f5f5a"


def main() -> None:
    plt.rcParams.update({"font.size": 13})
    fig, ax = plt.subplots(figsize=(8, 5), dpi=200)
    for name, (vals, color, marker, ls) in SERIES.items():
        xs = [u for u, v in zip(USERS, vals) if v is not None]
        ys = [v for v in vals if v is not None]
        ax.plot(xs, ys, color=color, marker=marker, linestyle=ls, linewidth=2, markersize=8, label=name)
    ax.axhline(0.90, color=INK, linestyle="--", linewidth=1, label="pass line 0.90")
    ax.annotate("0.243", (520, 0.243), textcoords="offset points", xytext=(8, -14), fontsize=11, color=INK)
    ax.annotate("0.951", (520, 0.951), textcoords="offset points", xytext=(-8, 8), fontsize=11, color=INK)
    ax.set_xticks(USERS)
    ax.set_xlabel("users", color=INK)
    ax.set_ylabel("standard attainment", color=INK)
    ax.set_ylim(-0.03, 1.05)
    ax.set_title("Two L4, one seed per point", loc="left", fontsize=14, color=INK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e4e4e0", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", frameon=False, fontsize=11)
    fig.tight_layout()
    fig.savefig(Path(__file__).with_suffix(".png"), facecolor="white")


if __name__ == "__main__":
    main()

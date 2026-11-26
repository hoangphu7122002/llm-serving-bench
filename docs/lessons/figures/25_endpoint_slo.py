"""SLO attainment measured at the gateway on one L4, standard vs relaxed tier.

Writes 25_endpoint_slo.png next to this script. Run: python 25_endpoint_slo.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Source: docs/CHANGELOG.md Step 152 (one run per level, 22-158 requests per level).
USERS = [4, 8, 16, 32]
STANDARD = [0.73, 0.83, 0.83, 0.87]
RELAXED = [1.00, 1.00, 0.96, 1.00]
INK = "#1f1f1d"


def main() -> None:
    plt.rcParams.update({"font.size": 13})
    fig, ax = plt.subplots(figsize=(8, 5), dpi=200)
    ax.plot(USERS, RELAXED, "o-", color="#2a78d6", linewidth=2, label="relaxed tier")
    ax.plot(USERS, STANDARD, "s--", color="#eb6834", linewidth=2, label="standard tier")
    for x, y in zip(USERS, STANDARD):
        ax.text(x, y - 0.045, f"{y:.2f}", ha="center", color=INK)
    for x, y in zip(USERS, RELAXED):
        ax.text(x, y + 0.02, f"{y:.2f}", ha="center", color=INK)
    ax.axhline(0.90, color=INK, linestyle=":", linewidth=1.2, label="pass line 0.90")
    ax.set_xscale("log", base=2)
    ax.set_xticks(USERS, [str(u) for u in USERS])
    ax.set_ylim(0.6, 1.1)
    ax.set_xlabel("users (think time 20 s)")
    ax.set_ylabel("attainment measured at the gateway")
    ax.set_title("One L4 behind the gateway, one run per level", loc="left", fontsize=14, color=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#e4e4e0", linewidth=0.8)
    ax.legend(loc="lower right", frameon=False, fontsize=11)
    fig.tight_layout()
    fig.savefig(Path(__file__).with_suffix(".png"), facecolor="white")


if __name__ == "__main__":
    main()

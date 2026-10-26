"""Prefix hit rate of one vLLM engine on one L4 as the number of users grows (measured, one level each).

Writes 19_hit_vs_users.png. Run: python 19_hit_vs_users.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

USERS = [150, 225, 300, 600, 750, 900]
HIT = [20.1, 14.6, 17.2, 11.9, 8.5, 8.3]


def main() -> None:
    plt.rcParams.update({"font.size": 12})
    fig, ax = plt.subplots(figsize=(7, 4), dpi=200)
    ax.plot(range(len(USERS)), HIT, marker="o", color="#2a78d6")
    for i, v in enumerate(HIT):
        ax.text(i, v + 1.0, f"{v}", ha="center", fontsize=11)
    ax.set_xticks(range(len(USERS)), [str(u) for u in USERS])
    ax.set_xlabel("users")
    ax.set_ylabel("prompt tokens served from cache (%)")
    ax.set_ylim(0, 30)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(Path(__file__).with_suffix(".png"))


if __name__ == "__main__":
    main()

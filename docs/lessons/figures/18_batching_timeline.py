"""Figure for lesson 18: static vs continuous batching, 8 requests on 4 slots (assumed lengths).

Writes 18_batching_timeline.png next to this script. Run: python 18_batching_timeline.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Assumed round numbers: answer lengths in tokens, one token per request per step, 4 slots.
LENGTHS = [10, 80, 20, 40, 10, 30, 20, 40]
SLOTS = 4
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#d9d8d2"
INK, MUTED = "#1f1f1d", "#5f5f5a"


def static() -> tuple[list[tuple[int, int, int, int]], int]:
    """Batches of 4; a batch ends when its longest answer ends."""
    bars, t = [], 0
    for b in range(0, len(LENGTHS), SLOTS):
        group = LENGTHS[b : b + SLOTS]
        for slot, n in enumerate(group):
            bars.append((slot, t, n, b + slot))
        t += max(group)
    return bars, t


def continuous() -> tuple[list[tuple[int, int, int, int]], int]:
    """A freed slot takes the next waiting request at the next step."""
    free = [0] * SLOTS
    bars = []
    for i, n in enumerate(LENGTHS):
        slot = free.index(min(free))
        bars.append((slot, free[slot], n, i))
        free[slot] += n
    return bars, max(free)


def draw(ax, bars, total, title) -> None:
    for slot, start, n, i in bars:
        ax.barh(slot, n, left=start, color=BLUE if i % 2 == 0 else ORANGE, edgecolor="white", linewidth=1.5)
        ax.text(start + n / 2, slot, f"r{i + 1}",
                ha="center", va="center", color="white", fontsize=11)
    ax.axvline(total, color=INK, linestyle="--", linewidth=1)
    ax.text(total + 1, -0.4, f"{total} steps", va="top", fontsize=12, color=INK)
    ax.set_xlim(0, 135)
    ax.set_yticks(range(SLOTS), [f"slot {s + 1}" for s in range(SLOTS)])
    ax.invert_yaxis()
    ax.set_title(title, loc="left", fontsize=13, color=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def main() -> None:
    plt.rcParams.update({"font.size": 12})
    s_bars, s_total = static()
    c_bars, c_total = continuous()
    useful = sum(LENGTHS)
    fig, (a, b) = plt.subplots(2, 1, figsize=(8, 5.6), dpi=200, sharex=True)
    draw(a, s_bars, s_total, f"Static batches of 4: slots {useful / (s_total * SLOTS):.0%} busy (computed)")
    draw(b, c_bars, c_total, f"Continuous: slots {useful / (c_total * SLOTS):.0%} busy (computed)")
    b.set_xlabel("decode steps (one token per request per step)", color=INK)
    fig.tight_layout()
    fig.savefig(Path(__file__).with_suffix(".png"), facecolor="white")
    print(s_total, c_total, useful / (s_total * SLOTS), useful / (c_total * SLOTS))


if __name__ == "__main__":
    main()

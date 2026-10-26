"""Numbers that motivate the next experiments (measured): miss rate by pending long prefill, and effect size vs seed noise.

Writes 27_next_step.png. Run: python 27_next_step.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main() -> None:
    plt.rcParams.update({"font.size": 11})
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 4), dpi=200)
    a.bar([0], [2], color="#2a78d6", width=0.5)
    a.bar([1], [58 - 16], bottom=[16], color="#d6572a", width=0.5)
    a.text(0, 3.5, "about 2", ha="center")
    a.text(1, 60, "16 to 58", ha="center")
    a.set_xticks([0, 1], ["no long prefill\npending", "one long prefill\npending"])
    a.set_ylabel("requests missing the SLO (%)")
    a.set_ylim(0, 70)
    a.set_title("Waiting behind a long prompt")
    b.bar([0, 1], [0.016, 0.05], color=["#2a78d6", "#999999"], width=0.5)
    b.text(0, 0.019, "+0.016", ha="center")
    b.text(1, 0.053, "up to 0.05", ha="center")
    b.set_xticks([0, 1], ["offload effect\n(unpaired)", "seed noise\n(sd)"])
    b.set_ylabel("SLO attainment")
    b.set_ylim(0, 0.07)
    b.set_title("Effect vs noise")
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(Path(__file__).with_suffix(".png"))


if __name__ == "__main__":
    main()

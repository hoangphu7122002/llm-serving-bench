"""Shared matplotlib style for the report figures: white background, A4-readable fonts, colour-blind-safe colours."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FIG = Path(__file__).resolve().parent.parent  # docs/report/figures
DATA = FIG / "data"
REPO = FIG.parents[2]
TRACES = REPO / "results" / "traces"

SRC_COLOR = {"azure-conv": "#0072B2", "azure-code": "#D55E00", "burstgpt": "#CC79A7"}
SRC_STYLE = {"azure-conv": "-", "azure-code": "--", "burstgpt": ":"}
CLS_COLOR = {"chat": "#4C78A8", "rag": "#F58518", "code": "#54A24B"}
CLASSES = ("chat", "rag", "code")

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 100,
        "savefig.dpi": 220,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    }
)


def save(fig, name: str) -> None:
    fig.savefig(FIG / name)
    plt.close(fig)
    print("wrote", name)

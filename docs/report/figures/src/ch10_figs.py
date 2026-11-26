"""Chapter 10 figures. Re-draw with:  python3 docs/report/figures/src/ch10_figs.py

Inputs : numbers copied with their source in the constants below (docs/reports/final-capacity-summary.md,
         docs/reports/results-slo-table.md, CHANGELOG steps 158, 167, 168); docs/report/figures/data/ch09-curves.csv.
Outputs: docs/report/figures/data/ch10-*.csv and docs/report/figures/fig-ch10-*.png
"""
from __future__ import annotations

import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

from style import DATA, plt, save

BLUE, ORANGE, GREEN, PINK, GREY, RED = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#666666", "#B2182B"

# ---------------------------------------------------------------------------------------------------------------
# Figure 1: evidence map. Each headline result against the kind of evidence behind it.
# kind: 3 = measured, three seeds; 1 = measured, one run; M = modelled or interpolated; A = assumed; N = not run
# Every row: (result, value shown, kind, source)
EVIDENCE = [
    ("1 × L4, standard edge", "225, borderline (0.906 ± 0.017)", "3", "final-capacity-summary.md; run 24a"),
    ("2 × L4, standard edge", "640 (0.931 ± 0.014)", "3", "final-capacity-summary.md; run 15f"),
    ("4 × L4, standard edge", "1,200 (0.924 ± 0.006)", "3", "final-capacity-summary.md; runs 18g, 18m"),
    ("4 × L4, first failing level", "1,500 (0.838)", "1", "final-capacity-summary.md; run 18h"),
    ("4 × L4, relaxed edge", "1,800 (0.930)", "1", "results-slo-table.md"),
    ("1 × L40S, standard edge", "1,434 SGLang; 1,602 vLLM", "1", "results-slo-table.md; sessions 9 and 10"),
    ("TensorRT-LLM, 1 × L40S", "1,518 users, 0.933", "1", "CHANGELOG step 167; run 30e"),
    ("Dynamo router, 2 × A100", "0.983 against 0.898 at 1,500", "1", "CHANGELOG step 168; runs 31a, 31c"),
    ("HiCache 64 GB host pool", "0.582 to 0.770 at 520 users", "1", "CHANGELOG step 158; runs 29a, 29b"),
    ("SLO through the gateway", "0.73 to 0.87 at 4 to 32 users", "1", "CHANGELOG step 152"),
    ("Edges 260 and 320 (first search)", "interpolated; fail with 3 seeds", "M", "note 10; note 15"),
    ("Users at other think times", "225 becomes 67 at Z = 103 s", "M", "Chapter 9, think-time model"),
    ("Offload saving, 64 GB pool", "20 to 24 % of prefill work", "M", "note 20; Chapter 7"),
    ("Price of a GPU-hour", "0.80 USD per L4, GPU only", "A", "runbook-gpu-session-modal.md"),
    ("Think time and code share", "351.5 s mean; 10 % code", "A", "Chapter 3; assistant-mix.yaml"),
    ("Offload on TensorRT-LLM, KVBM", "host offload, KVBM: untested", "N", "Chapter 7, tests not run"),
    ("Prefill/decode split, fast link", "NIXL did not start; untested", "N", "note 19; CHANGELOG step 168"),
]
KIND_COLS = [("3", "measured,\nthree seeds"), ("1", "measured,\none run"), ("M", "modelled,\ninterpolated"),
             ("A", "assumed"), ("N", "not run")]


def fig_evidence():
    ev = pd.DataFrame(EVIDENCE, columns=["result", "value", "kind", "source"])
    ev.to_csv(DATA / "ch10-evidence.csv", index=False)
    n = len(ev)
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    style = {"3": ("o", BLUE, BLUE), "1": ("o", "white", ORANGE), "M": ("D", PINK, PINK),
             "A": ("s", GREY, GREY), "N": ("X", "white", RED)}
    xs = {k: 1.6 * i for i, (k, _) in enumerate(KIND_COLS)}
    for r, row in ev.iterrows():
        y = n - 1 - r
        for k, _ in KIND_COLS:
            ax.plot(xs[k], y, marker="s", ms=13, mfc="#f4f4f4", mec="none", ls="")
        m, fc, ec = style[row.kind]
        ax.plot(xs[row.kind], y, marker=m, ms=8.5, mfc=fc, mec=ec, mew=1.6, ls="")
        ax.text(8.2, y, row.value, va="center", ha="left", fontsize=7.8)
    ax.set_yticks(range(n))
    ax.set_yticklabels(ev.result[::-1], fontsize=8)
    ax.set_xticks([1.6 * i for i in range(len(KIND_COLS))])
    ax.set_xticklabels([t for _, t in KIND_COLS], fontsize=7.4)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.grid(False)
    for s in ("left", "bottom", "top"):
        ax.spines[s].set_visible(False)
    ax.set_xlim(-0.6, 12.8)
    ax.set_ylim(-0.6, n - 0.4)
    for y in (n - 1 - 9.5, n - 1 - 12.5, n - 1 - 14.5):
        ax.axhline(y, color="#bbbbbb", lw=0.6)
    save(fig, "fig-ch10-evidence.png")


# ---------------------------------------------------------------------------------------------------------------
# Figure 2: users per GPU and per USD of GPU rent per hour at the three tiers.
# (holds, fails, seeds at holds) per layout and tier; None = no level passes.
# L4: docs/reports/final-capacity-summary.md and results-slo-table.md; L40S (SGLang): results-slo-table.md sessions 9a, 9b, 10a, 10b.
CAP = {
    "1xL4": {"gpus": 1, "price": 0.80, "strict": (None, 150, 3), "standard": (225, 260, 3), "relaxed": (260, 560, 3)},
    "2xL4": {"gpus": 2, "price": 0.80, "strict": (None, 400, 3), "standard": (640, 800, 3), "relaxed": (800, 1100, 3)},
    "4xL4": {"gpus": 4, "price": 0.80, "strict": (None, 800, 1), "standard": (1200, 1500, 3), "relaxed": (1800, 2400, 1)},
    "1xL40S": {"gpus": 1, "price": 1.95, "strict": (900, 1350, 1), "standard": (1434, 1518, 1), "relaxed": (1687, 2025, 1)},
}
LAYOUTS = ("1xL4", "2xL4", "4xL4", "1xL40S")
LABEL = {"1xL4": r"1 $\times$ L4", "2xL4": r"2 $\times$ L4", "4xL4": r"4 $\times$ L4", "1xL40S": r"1 $\times$ L40S"}
COLOR = {"1xL4": BLUE, "2xL4": ORANGE, "4xL4": GREEN, "1xL40S": PINK}
TIERS = ("strict", "standard", "relaxed")


def capacity_table() -> pd.DataFrame:
    rows = []
    for lay in LAYOUTS:
        c = CAP[lay]
        for t in TIERS:
            holds, fails, seeds = c[t]
            rows.append({"layout": lay, "tier": t, "holds": holds, "fails": fails, "seeds": seeds,
                         "per_gpu": None if holds is None else holds / c["gpus"],
                         "price_per_gpu_h": c["price"],
                         "per_usd_h": None if holds is None else holds / (c["gpus"] * c["price"])})
    df = pd.DataFrame(rows)
    df.to_csv(DATA / "ch10-capacity.csv", index=False)
    return df


def fig_capacity():
    df = capacity_table()
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.2))
    w = 0.2
    for ax, col, ttl, ymax in ((axes[0], "per_gpu", "users per GPU", 1900), (axes[1], "per_usd_h", "users per USD of GPU rent per hour", 900)):
        for ti, t in enumerate(TIERS):
            for li, lay in enumerate(LAYOUTS):
                r = df[(df.layout == lay) & (df.tier == t)].iloc[0]
                x = ti + (li - 1.5) * w
                if pd.isna(r[col]):
                    continue
                single = r.seeds == 1
                ax.bar(x, r[col], width=w * 0.92, color=COLOR[lay], alpha=0.35 if single else 1.0,
                       hatch="///" if single else None, edgecolor=COLOR[lay], lw=0.8)
                ax.text(x, r[col] + ymax * 0.012, f"{int(r[col] + 0.5):,}", ha="center", va="bottom", fontsize=6.6, rotation=90)
        ax.text(-0.2, ymax * 0.03, "no L4\nlayout\nholds\nstrict", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(range(3))
        ax.set_xticklabels(TIERS)
        ax.set_ylim(0, ymax)
        ax.set_xlim(-0.75, 2.5)
        ax.set_title(ttl, loc="left")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.grid(axis="x", visible=False)
    handles = [Patch(facecolor=COLOR[l], edgecolor=COLOR[l], label=LABEL[l]) for l in LAYOUTS]
    handles.append(Patch(facecolor="white", edgecolor=GREY, hatch="///", label="one run at the edge"))
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.07), fontsize=7.8)
    fig.tight_layout()
    save(fig, "fig-ch10-capacity.png")


# ---------------------------------------------------------------------------------------------------------------
# Figure 3: two results of 2026-10-24 (CHANGELOG steps 167 and 168), one seed each.
ENGINES = pd.DataFrame(
    [  # run, series, users, standard attainment (CHANGELOG step 167; 30a: "0.001 at U 1350 and 1518")
        ("30e", "TensorRT-LLM, budget 2,048", 1350, 0.950), ("30e", "TensorRT-LLM, budget 2,048", 1518, 0.933),
        ("30e", "TensorRT-LLM, budget 2,048", 1687, 0.891),
        ("30a", "TensorRT-LLM, budget 256", 1350, 0.001), ("30a", "TensorRT-LLM, budget 256", 1518, 0.001),
        ("9a/9b/10a/10b", "SGLang, chunk 256", 1350, 0.982), ("9a/9b/10a/10b", "SGLang, chunk 256", 1518, 0.849),
        ("9a/9b/10a/10b", "SGLang, chunk 256", 1687, 0.733),
        ("9a/9b/10a/10b", "vLLM, budget 256", 1350, 0.985), ("9a/9b/10a/10b", "vLLM, budget 256", 1518, 0.959),
        ("9a/9b/10a/10b", "vLLM, budget 256", 1687, 0.883),
    ], columns=["run", "series", "users", "standard"])
DYNAMO = pd.DataFrame(  # CHANGELOG step 168, Dynamo 1.6.0, vLLM backend, 2 x A100-80GB, bf16, aggregated, 2 workers
    [("KV-aware router", 1500, 0.983), ("KV-aware router", 2250, 0.960), ("KV-aware router", 3000, 0.863),
     ("round robin", 1500, 0.898), ("round robin", 2250, 0.871), ("round robin", 3000, 0.652)],
    columns=["series", "users", "standard"])


def fig_engines():
    ENGINES.to_csv(DATA / "ch10-engines-l40s.csv", index=False)
    DYNAMO.to_csv(DATA / "ch10-dynamo-a100.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.0))
    ax = axes[0]
    sty = {"TensorRT-LLM, budget 2,048": (BLUE, "o", "-"), "TensorRT-LLM, budget 256": (RED, "X", ":"),
           "SGLang, chunk 256": (ORANGE, "s", "--"), "vLLM, budget 256": (GREEN, "^", "-.")}
    for s, g in ENGINES.groupby("series", sort=False):
        c, m, ls = sty[s]
        ax.plot(g.users, g.standard, color=c, marker=m, ls=ls, ms=5.5, lw=1.2, label=s)
    ax.axhline(0.90, color=GREY, lw=0.9, ls="--", label="pass line 0.90")
    ax.set_xlabel("users on one L40S")
    ax.set_ylabel("standard attainment")
    ax.set_title("(a) three engines, one L40S", loc="left")
    ax.set_xticks([1350, 1518, 1687])
    ax.set_xticklabels(["1,350", "1,518", "1,687"])
    ax.set_ylim(-0.03, 1.05)
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.36), frameon=False, fontsize=7.3)
    ax = axes[1]
    for s, c, m, ls in (("KV-aware router", BLUE, "o", "-"), ("round robin", ORANGE, "s", "--")):
        g = DYNAMO[DYNAMO.series == s]
        ax.plot(g.users, g.standard, color=c, marker=m, ls=ls, ms=5.5, lw=1.2, label=s)
    ax.axhline(0.90, color=GREY, lw=0.9, ls="--", label="pass line 0.90")
    ax.set_xlabel("users on 2 $\\times$ A100")
    ax.set_title("(b) Dynamo router, two A100", loc="left")
    ax.set_xticks([1500, 2250, 3000])
    ax.set_xticklabels(["1,500", "2,250", "3,000"])
    ax.set_ylim(0.55, 1.03)
    ax.legend(loc="lower left", frameon=False, fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig-ch10-engines.png")


if __name__ == "__main__":
    fig_evidence()
    fig_capacity()
    fig_engines()

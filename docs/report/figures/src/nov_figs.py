"""Figures of the November report update (CHANGELOG steps 186 to 192). Re-draw with:

    uv run --with matplotlib --with pandas --with pyarrow --with polars --with pyyaml python docs/report/figures/src/nov_figs.py

Inputs (every number comes from a file in the repository; hand-copied numbers name their CHANGELOG step or note):
  - results/runs/2026103*_session34{a,b,c}_*/report/report.md          (TensorRT-LLM budget 2,048 on one L4; 60-minute soak)
  - docs/report/figures/data/ch05-slo-rows.csv                             (SGLang reference levels 8a, 24a, 12a)
  - results/analysis/report/length-wait.md                             (Step 188, parsed)
  - results/runs/20261008-2029_session3_backends/capacity-{baseline,best}/levels/U=*.parquet (Step 186 fit, per request)
  - results/analysis/report/cost-fit.txt                               (Step 186 ceiling rows, parsed)
  - docs/CHANGELOG.md steps 190, 191 and 192 (soak windows, telemetry, TPOT tail; hand-copied below, each constant names its step)
Outputs: docs/report/figures/data/ch04-fit.csv, ch04-ceiling.csv, ch05-trtllm-l4.csv, ch05-tpot-tail.csv, ch09-length-wait.csv,
         ch09-soak.csv, ch09-telemetry.csv and docs/report/figures/fig-ch04-fit.png, fig-ch05-trtllm-l4.png,
         fig-ch09-length-wait.png, fig-ch09-soak.png
"""
# ruff: noqa: E501  (figure script: wide caption and data lines, as cost_fit.py)
from __future__ import annotations

import re
import sys

import numpy as np
import pandas as pd
from style import DATA, REPO, plt, save

sys.path.insert(0, str(REPO / "scripts" / "analysis"))
import cost_fit  # noqa: E402  (ols, ttft_ms, load_level: the same code that wrote results/analysis/report/cost-fit.txt)

ENG_COLOR = {"SGLang": "#0072B2", "vLLM": "#D55E00", "TensorRT-LLM": "#CC79A7"}
GREY = "#7F7F7F"
RUNS = REPO / "results" / "runs"


def passline(ax, y=0.90):
    ax.axhline(y, color="#333333", lw=0.8, ls=":", zorder=1)


# ------------------------------------------------------------------ light reports of runs 34a, 34b, 34c
def every_repeat(run_glob: str) -> pd.DataFrame:
    """Rows of the 'Every repeat' table of a light report (U, seed, strict, standard, relaxed, ..., n)."""
    path = next(RUNS.glob(run_glob)) / "report" / "report.md"
    text = path.read_text()
    block = text.split("### Every repeat", 1)[1]
    lines = [ln for ln in block.splitlines() if ln.startswith("| ") and not ln.startswith("| U ")]
    rows = []
    for ln in lines:
        cells = [c.strip() for c in ln.strip("|").split("|")]
        if not cells[0].isdigit():
            continue
        rows.append({"U": int(cells[0]), "seed": int(cells[1]), "strict": float(cells[2]), "standard": float(cells[3]),
                     "relaxed": float(cells[4]), "n": int(cells[-2]), "source": str(path.relative_to(REPO))})
    return pd.DataFrame(rows)


def trtllm_data() -> pd.DataFrame:
    parts = []
    for run, engine, glob in (("34a", "TensorRT-LLM", "*_session34a_*"), ("34c", "TensorRT-LLM", "*_session34c_*"),
                              ("34b", "SGLang", "*_session34b_*")):
        d = every_repeat(glob)
        d.insert(0, "engine", engine)
        d.insert(0, "run", run)
        d["standard_sd"] = np.nan
        parts.append(d)
    ref = pd.read_csv(DATA / "ch05-slo-rows.csv")
    keep = {("8a", 150), ("24a", 225), ("12a", 260), ("4e", 300)}  # 24a (three seeds) is the reference at 225
    ref = ref[[(s, u) in keep for s, u in zip(ref["session"], ref["U"], strict=True)]]
    parts.append(pd.DataFrame({
        "run": ref["session"], "engine": "SGLang", "U": ref["U"], "seed": ref["seeds"].astype(str),
        "strict": ref["strict"], "standard": ref["standard"], "relaxed": ref["relaxed"], "n": ref["n"],
        "source": "docs/report/figures/data/ch05-slo-rows.csv", "standard_sd": ref["standard_sd"]}))
    out = pd.concat(parts, ignore_index=True)
    out.to_csv(DATA / "ch05-trtllm-l4.csv", index=False)
    return out


# CHANGELOG step 192 (scripts/analysis/tpot_tail.py on the pulled level files; status ok, >= 2 tokens; TPOT = mean token gap)
TPOT_TAIL = [
    # label, U, share of requests with TPOT > 50 ms, TPOT p50 ms, TTFT p50 s, TPOT p90 ms for prompts <1k / 1-3k / >=3k
    ("TensorRT-LLM 34a", 225, 0.195, 27, 0.36, None, None, None),
    ("TensorRT-LLM 34c", 225, 0.185, 27, 0.37, None, None, None),
    ("TensorRT-LLM", 225, None, None, None, 55, 71, 129),
    ("SGLang 34b", 200, 0.010, 23, 0.30, 30, 31, 40),
]


def tpot_tail_data() -> pd.DataFrame:
    d = pd.DataFrame(TPOT_TAIL, columns=["label", "U", "share_tpot_over_50ms", "tpot_p50_ms", "ttft_p50_s",
                                         "tpot_p90_lt1k_ms", "tpot_p90_1to3k_ms", "tpot_p90_ge3k_ms"])
    d["source"] = "CHANGELOG step 192"
    d.to_csv(DATA / "ch05-tpot-tail.csv", index=False)
    return d


def fig_trtllm():
    d = trtllm_data()
    tail = tpot_tail_data()
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.0, 2.7), gridspec_kw={"width_ratios": [1.25, 0.8, 1.15], "wspace": 0.45})
    for run, mk, ls in (("34a", "^", "-"), ("34c", "v", "--")):
        r = d[d["run"] == run].sort_values("U")
        a.plot(r["U"], r["standard"], marker=mk, ls=ls, color=ENG_COLOR["TensorRT-LLM"], label=f"TensorRT-LLM, {run}")
    s = d[(d["engine"] == "SGLang") & (d["run"] != "34b")].sort_values("U")
    a.errorbar(s["U"], s["standard"], yerr=s["standard_sd"].fillna(0), marker="o", color=ENG_COLOR["SGLang"], capsize=2,
               label="SGLang (8a, 24a, 12a, 4e)")
    soak = d[d["run"] == "34b"]
    a.plot(soak["U"], soak["standard"], marker="D", ls="none", mfc="white", color=ENG_COLOR["SGLang"], label="SGLang, 60 min (34b)")
    passline(a)
    a.set_ylim(0.70, 1.0)
    a.set_xlim(130, 320)
    a.set_xlabel("users $U$")
    a.set_ylabel("standard attainment")
    a.set_title("(a) one L4, budget 2,048")
    a.legend(loc="center left", bbox_to_anchor=(0.0, 0.47), fontsize=6.6, frameon=False)

    labels = ["TRT 34a", "TRT 34c", "SGLang 34b"]
    vals = [tail.loc[0, "share_tpot_over_50ms"], tail.loc[1, "share_tpot_over_50ms"], tail.loc[3, "share_tpot_over_50ms"]]
    cols = [ENG_COLOR["TensorRT-LLM"]] * 2 + [ENG_COLOR["SGLang"]]
    b.bar(labels, [v * 100 for v in vals], color=cols)
    for i, v in enumerate(vals):
        b.text(i, v * 100 + 0.6, f"{v * 100:.1f}", ha="center", fontsize=7.5)
    b.set_ylabel("requests with TPOT > 50 ms (%)")
    b.set_title("(b) TPOT tail")
    b.tick_params(axis="x", labelsize=7, rotation=20)
    b.set_ylim(0, 25)

    x = np.arange(3)
    trt = tail.loc[2, ["tpot_p90_lt1k_ms", "tpot_p90_1to3k_ms", "tpot_p90_ge3k_ms"]].astype(float).to_numpy()
    sg = tail.loc[3, ["tpot_p90_lt1k_ms", "tpot_p90_1to3k_ms", "tpot_p90_ge3k_ms"]].astype(float).to_numpy()
    c.bar(x - 0.2, trt, 0.4, color=ENG_COLOR["TensorRT-LLM"], label="TensorRT-LLM, $U=225$")
    c.bar(x + 0.2, sg, 0.4, color=ENG_COLOR["SGLang"], label="SGLang, $U=200$")
    c.axhline(50, color="#333333", lw=0.8, ls=":")
    c.text(2.45, 52, "50 ms", fontsize=7, ha="right")
    c.set_xticks(x, ["<1k", "1-3k", "$\\geq$3k"])
    c.set_xlabel("prompt tokens")
    c.set_ylabel("TPOT p90 (ms)")
    c.set_title("(c) TPOT p90 by prompt length")
    c.legend(fontsize=6.6, frameon=False, loc="upper left")
    save(fig, "fig-ch05-trtllm-l4.png")


# ------------------------------------------------------------------ length-wait table (step 188)
LW_ENGINE = {"12a": "SGLang", "12b": "vLLM", "32a": "vLLM", "32b": "vLLM + 64 GiB host", "33a": "vLLM",
             "33b": "vLLM + 64 GiB host", "9a": "SGLang (L40S)", "9b": "vLLM (L40S)"}


def length_wait_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    path = REPO / "results" / "analysis" / "report" / "length-wait.md"
    text = path.read_text()
    wait_block = text.split("## TTFT by bucket and pending flag", 1)[1].split("## Prefix-cache hit by bucket", 1)[0]
    hit_block = text.split("## Prefix-cache hit by bucket", 1)[1].split("## Answer identity", 1)[0]

    def rows(block, ncols):
        out = []
        for ln in block.splitlines():
            if not re.match(r"\| \d+[ab] \|", ln):
                continue
            cells = [c.strip() for c in ln.strip("|").split("|")]
            if len(cells) == ncols:
                out.append(cells)
        return out

    w = pd.DataFrame(rows(wait_block, 8), columns=["run", "engine", "U", "group", "n", "ttft_p50_s", "ttft_p90_s", "miss_rate"])
    w = w.astype({"U": int, "n": int, "ttft_p50_s": float, "ttft_p90_s": float, "miss_rate": float})
    w["engine"] = w["run"].map(LW_ENGINE)
    w["source"] = str(path.relative_to(REPO))
    w.to_csv(DATA / "ch09-length-wait.csv", index=False)
    h = pd.DataFrame(rows(hit_block, 6), columns=["run", "engine", "U", "bucket", "n", "prefix_hit"])
    h = h.astype({"U": int, "n": int, "prefix_hit": float})
    h["engine"] = h["run"].map(LW_ENGINE)
    return w, h


def fig_length_wait():
    w, h = length_wait_data()
    cells = [("12a", 260), ("12a", 560), ("12b", 320), ("12b", 615), ("32a", 320), ("32b", 320), ("33a", 520), ("33b", 520)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.8), gridspec_kw={"width_ratios": [1.5, 1.0], "wspace": 0.3})
    x = np.arange(len(cells))
    pend = [w[(w.run == r) & (w.U == u) & (w.group == "pending >=3k")].miss_rate.item() for r, u in cells]
    nopend = [w[(w.run == r) & (w.U == u) & (w.group == "no >=3k pending")].miss_rate.item() for r, u in cells]
    a.bar(x - 0.2, np.array(pend) * 100, 0.4, color="#D55E00", label="a prompt of $\\geq$3,000 tokens pending")
    a.bar(x + 0.2, np.array(nopend) * 100, 0.4, color="#0072B2", label="none pending")
    a.set_xticks(x, [f"{r}\n{u}" for r, u in cells], fontsize=7)
    a.set_ylabel("TTFT misses (%)")
    a.set_xlabel("run and users $U$ (one L4)")
    a.set_title("(a) misses with and without a long prompt pending")
    a.legend(fontsize=7, frameon=False, loc="upper left")
    a.set_ylim(0, 80)

    buckets = ["<1k", "1-3k", ">=3k"]
    xb = np.arange(3)
    for i, (run, col, hatch) in enumerate((("32a", "#9ecae1", None), ("32b", "#3182bd", None),
                                           ("33a", "#fdae6b", "//"), ("33b", "#e6550d", "//"))):
        vals = [h[(h.run == run) & (h.bucket == bk)].prefix_hit.item() * 100 for bk in buckets]
        u = h[h.run == run].U.iloc[0]
        lab = f"{run}, {u}, {'64 GiB host' if run.endswith('b') else 'no host tier'}"
        b.bar(xb + (i - 1.5) * 0.2, vals, 0.2, color=col, hatch=hatch, edgecolor="white", label=lab)
    b.set_xticks(xb, ["<1k", "1-3k", "$\\geq$3k"])
    b.set_xlabel("prompt tokens")
    b.set_ylabel("prefix hit (%)")
    b.set_title("(b) prefix hit by prompt length, vLLM")
    b.legend(fontsize=6.4, frameon=False, loc="upper right")
    b.set_ylim(0, 65)
    save(fig, "fig-ch09-length-wait.png")


# ------------------------------------------------------------------ soak and telemetry (steps 190, 191)
# CHANGELOG step 190: run 34b, SGLang FP8 chunk 256, one L4, U = 200, one 60-minute window, TTFT p90 per 10-minute window.
SOAK_TTFT_P90_S = [1.77, 1.17, 0.91, 1.10, 1.36, 1.19]
# CHANGELOG step 191: run 34c (TensorRT-LLM budget 2,048), smi sampler per level.
TELEMETRY_34C = [  # U, GPU util %, share of samples with the power cap set %, mean SM clock MHz, standard attainment
    (150, 50, 25, 1822, 0.768),
    (225, 96, 89, 1639, 0.789),
    (300, 99, 94, 1541, 0.776),
]
MAX_SM_CLOCK_MHZ = 2040  # step 190 (maximum SM clock reported by the sampler)


def fig_soak():
    soak = pd.DataFrame({"window_min": [f"{10 * i}-{10 * (i + 1)}" for i in range(6)], "ttft_p90_s": SOAK_TTFT_P90_S,
                         "source": "CHANGELOG step 190 (run 34b)"})
    soak.to_csv(DATA / "ch09-soak.csv", index=False)
    tel = pd.DataFrame(TELEMETRY_34C, columns=["U", "util_pct", "power_cap_share_pct", "sm_clock_mhz", "standard"])
    tel["clock_share_of_max_pct"] = tel["sm_clock_mhz"] / MAX_SM_CLOCK_MHZ * 100
    tel["source"] = "CHANGELOG step 191 (run 34c)"
    tel.to_csv(DATA / "ch09-telemetry.csv", index=False)

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw={"wspace": 0.35})
    a.bar(soak["window_min"], soak["ttft_p90_s"], color=ENG_COLOR["SGLang"])
    for i, v in enumerate(soak["ttft_p90_s"]):
        a.text(i, v + 0.03, f"{v:.2f}", ha="center", fontsize=7.5)
    a.axhline(1.0, color="#333333", lw=0.8, ls=":")
    a.text(5.45, 1.0, " 1 s\n chat", fontsize=6.5, ha="left", va="center", clip_on=False)
    a.axhline(2.0, color="#333333", lw=0.8, ls="--")
    a.text(5.45, 2.0, " 2 s\n rag, code", fontsize=6.5, ha="left", va="center", clip_on=False)
    a.set_ylim(0, 2.3)
    a.set_xlabel("minutes of the 60-minute window")
    a.set_ylabel("TTFT p90 (s)")
    a.set_title("(a) SGLang, $U=200$, 60 minutes (34b)")
    a.tick_params(axis="x", labelsize=7.5)

    x = np.arange(len(tel))
    b.bar(x - 0.27, tel["util_pct"], 0.27, color="#999999", label="GPU busy")
    b.bar(x, tel["power_cap_share_pct"], 0.27, color="#D55E00", label="power cap set (share of samples)")
    b.bar(x + 0.27, tel["clock_share_of_max_pct"], 0.27, color="#009E73", label="mean SM clock / 2,040 MHz")
    b.plot(x, tel["standard"] * 100, marker="o", color=ENG_COLOR["TensorRT-LLM"], label="standard attainment")
    b.set_xticks(x, [str(u) for u in tel["U"]])
    b.set_xlabel("users $U$")
    b.set_ylabel("%")
    b.set_ylim(0, 128)
    b.set_title("(b) TensorRT-LLM, one L4 (34c)")
    b.legend(fontsize=6.4, frameon=False, loc="upper left", ncol=2)
    save(fig, "fig-ch09-soak.png")


# ------------------------------------------------------------------ fit and ceiling (step 186)
FIT_GROUPS = {"capacity-baseline": "bf16, Triton, PyTorch sampler", "capacity-best": "bf16, FlashInfer, mixed chunk"}
# cost-fit.txt section 1: single-stream TPOT c (ms) of each group, used for the turn time of the ceiling rows below
FIT_TPOT_C_MS = {"capacity-baseline": 34.1, "capacity-best": 33.5}


def fit_data() -> pd.DataFrame:
    """Per-request TTFT of the light levels (U <= 4) of run 3, with the turn number of the conversation (0 = first turn)."""
    import polars as pl

    rows = []
    for group in FIT_GROUPS:
        lv = RUNS / "20261008-2029_session3_backends" / group / "levels"
        for u in (1, 2, 3, 4):
            for r in pl.read_parquet(lv / f"U={u}.parquet").iter_rows(named=True):
                tt = r["token_times"]
                if r["status"] == "ok" and tt is not None and len(tt) >= 2:  # same filter as cost_fit.load_level
                    rows.append({"group": group, "U": u, "turn": r["turn"], "klass": r["klass"], "in_tok": r["in_tok"],
                                 "ttft_ms": cost_fit.ttft_ms(r["t_send"], tt)})
    d = pd.DataFrame(rows)
    d.to_csv(DATA / "ch04-fit.csv", index=False)
    return d


def fit_params(d: pd.DataFrame) -> pd.DataFrame:
    """TTFT = a + b x prompt tokens per group: all requests (as cost_fit.py, Step 186), first turns, later turns.
    95 % intervals: cost_fit.bootstrap_ols, 2000 reps, seed 0. Ceiling: cost_fit.ceiling with turn = a + b x 2004 + 95 x c."""
    rows = []
    for group in FIT_GROUPS:
        for subset, sel in (("all", d.group == group), ("first turn", (d.group == group) & (d.turn == 0)),
                            ("later turns", (d.group == group) & (d.turn > 0))):
            g = d[sel]
            a, b = cost_fit.ols(g.in_tok.tolist(), g.ttft_ms.tolist())
            (alo, ahi), (blo, bhi) = cost_fit.bootstrap_ols(g.in_tok.tolist(), g.ttft_ms.tolist(), 2000)
            turn_s = (a + b * cost_fit.MEAN_IN_TOK + (cost_fit.MEAN_OUT_TOK - 1) * FIT_TPOT_C_MS[group]) / 1000
            ceil = cost_fit.ceiling(b, turn_s, edge=225) if b > 0.05 else None
            rows.append({"group": group, "subset": subset, "n": len(g), "a_ms": a, "a_lo": alo, "a_hi": ahi, "b_ms_tok": b,
                         "b_lo": blo, "b_hi": bhi, "tok_s": 1000 / b, "share_bf16_peak": 0.0665 / b,
                         "users_ceiling": ceil["users"] if ceil else np.nan,
                         "busy_at_225": ceil["busy_at_edge"] if ceil else np.nan})
    p = pd.DataFrame(rows)
    p["source"] = "ch04-fit.csv (results/runs/20261008-2029_session3_backends/capacity-*/levels/U=1..4.parquet)"
    p.to_csv(DATA / "ch04-fit-params.csv", index=False, float_format="%.5f")
    return p


def ceiling_data() -> pd.DataFrame:
    path = REPO / "results" / "analysis" / "report" / "cost-fit.txt"
    block = path.read_text().split("## 2.", 1)[1].split("## 3.", 1)[0]
    rows = []
    for ln in block.splitlines():
        cells = [c.strip() for c in ln.split("|")]
        if len(cells) == 8 and re.match(r"\d", cells[1]):
            rows.append({"source_row": cells[0], "ms_per_tok": float(cells[1]), "users_cap": int(cells[5].replace(",", "")),
                         "busy_at_edge_pct": int(cells[6].rstrip("%"))})
    d = pd.DataFrame(rows)
    d["source"] = str(path.relative_to(REPO))
    d.to_csv(DATA / "ch04-ceiling.csv", index=False)
    return d


def fig_fit():
    d = fit_data()
    p = fit_params(d)
    ceil = ceiling_data()
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw={"width_ratios": [1.0, 1.0], "wspace": 0.75})
    xs = np.linspace(0, 8000, 50)
    g = d[d.group == "capacity-baseline"]
    a.scatter(g[g.turn == 0].in_tok, g[g.turn == 0].ttft_ms, s=6, alpha=0.5, color="#D55E00", lw=0, label="first turn")
    a.scatter(g[g.turn > 0].in_tok, g[g.turn > 0].ttft_ms, s=6, alpha=0.5, color="#0072B2", lw=0, marker="^",
              label="later turns")
    pb = p[p.group == "capacity-baseline"].set_index("subset")
    for subset, col, ls in (("all", "#333333", "-"), ("first turn", "#D55E00", "-"), ("later turns", "#0072B2", "-")):
        r = pb.loc[subset]
        a.plot(xs, r.a_ms + r.b_ms_tok * xs, color=col, lw=1.3, ls=ls)
    a.plot(xs, 0.197 * xs, color=GREY, lw=1.0, ls="--")
    r = pb.loc["all"]
    a.text(7900, r.a_ms + r.b_ms_tok * 7900 - 90, f"all: {r.b_ms_tok:.3f}", fontsize=7, ha="right")
    r = pb.loc["first turn"]
    a.text(2900, r.a_ms + r.b_ms_tok * 2900 + 40, f"first: {r.b_ms_tok:.3f}", fontsize=7, ha="right", color="#D55E00")
    r = pb.loc["later turns"]
    a.text(7900, r.a_ms + r.b_ms_tok * 7900 + 30, f"later: {r.b_ms_tok:.3f}", fontsize=7, ha="right", color="#0072B2")
    a.text(7900, 0.197 * 7900 - 330, "FP8 chunk 256:\n0.197 (note 12)", fontsize=6.5, ha="right", color=GREY)
    a.set_ylim(0, 1700)
    a.set_xlim(0, 8000)
    a.set_xlabel("prompt tokens")
    a.set_ylabel("TTFT (ms)")
    a.set_title("(a) bf16, $U \\leq 4$, run 3; slope ms/token")
    a.legend(fontsize=7, frameon=False, loc="upper left", markerscale=2)

    rows = [("FP8 chunk 256 (0.197)", float(ceil[ceil.ms_per_tok == 0.197].users_cap.item()), "#BBBBBB")]
    for group, short in (("capacity-baseline", "default"), ("capacity-best", "FlashInfer")):
        pg = p[p.group == group].set_index("subset")
        b_all = round(pg.loc["all"].b_ms_tok, 3)  # the pooled rows are read from cost-fit.txt (Step 186)
        rows.append((f"bf16 {short}, all ({b_all:.3f})", float(ceil[ceil.ms_per_tok == b_all].users_cap.item()), "#DDDDDD"))
        rows.append((f"bf16 {short}, first ({pg.loc['first turn'].b_ms_tok:.3f})", pg.loc["first turn"].users_ceiling,
                     "#F4B183"))
    rows.sort(key=lambda t: t[1])
    y = np.arange(len(rows))
    b.barh(y, [r[1] for r in rows], color=[r[2] for r in rows])
    for yi, r in zip(y, rows, strict=True):
        b.text(r[1] * 1.05, yi, f"{r[1]:,.0f}", va="center", fontsize=7)
    b.axvline(225, color=ENG_COLOR["SGLang"], lw=1.4)
    b.text(232, len(rows) - 0.45, "edge 225", color=ENG_COLOR["SGLang"], fontsize=7)
    b.axvline(159, color="#D55E00", lw=1.2, ls="--")
    b.text(152, len(rows) - 0.45, "sim. 159", color="#D55E00", fontsize=7, ha="right")
    b.set_yticks(y, [r[0] for r in rows], fontsize=7)
    b.set_ylim(-0.6, len(rows) - 0.1)
    b.set_xscale("log")
    b.set_xlim(100, 4000)
    b.set_xlabel("users (log scale)")
    b.set_title("(b) users if prefill alone filled the L4")
    save(fig, "fig-ch04-fit.png")


if __name__ == "__main__":
    fig_fit()
    fig_trtllm()
    fig_length_wait()
    fig_soak()

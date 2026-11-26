"""Chapter 8 data tables. Re-create with (from docs/report/figures/src):  python ch08_extract.py

Reads  : results/spike/*.json (Modal spike S2 in region and S7), scripts/analysis/autoscale_sim.py (the scaling simulation of note 25),
         and hand-copied numbers of notes 26, 29, 32 and CHANGELOG steps 143 to 148 (each with its source in the rows).
Writes : docs/report/figures/data/ch08-*.csv  (listed in docs/report/figures/data/SOURCES.txt)
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from style import DATA, REPO

SPIKE = REPO / "results" / "spike"
sys.path.insert(0, str(REPO / "scripts" / "analysis"))
import autoscale_sim as sim  # noqa: E402  (stdlib only; the same code that wrote docs/reports/autoscale-sim.md)

# The script has no price argument; its module constant is 1.1 (unsourced). The report uses the Modal list price of an L4, GPU only. The cost is
# gpu_min / 60 x price, so the override gives exactly the result of the script at 0.80. docs/reports/autoscale-sim.md is left as it is.
sim.PRICE_GPU_H = 0.80


def s2_in_region() -> pd.DataFrame:
    rows = json.loads((SPIKE / "20261016-184853_s2-remote.json").read_text())["result"]["rows"]
    out = [
        dict(streams=r["level"], calls=r["calls"], ok=r["ok"], failed=r["failed"], ttft_p50_s=r["ttft_s"]["p50"], ttft_p95_s=r["ttft_s"]["p95"], containers=r["containers"])
        for r in rows
    ]
    return pd.DataFrame(out)


def s7() -> pd.DataFrame:
    """Run B (GPU in eu-south, both paths) and run A (GPU in us-east, via Modal only), mix 500 in / 150 out and 3000 in / 150 out."""
    rows = []
    b = json.loads((SPIKE / "20261017-065853_s7.json").read_text())
    for mix in b["mixes"]:
        for path, key in (("direct (run B)", "direct"), ("via Modal (run B)", "via_modal")):
            for r in mix[key]["rows"]:
                rows.append(dict(path=path, in_tokens=mix["in"], streams=r["level"], ttft_p50_s=r["ttft_s"]["p50"], ttft_p95_s=r["ttft_s"]["p95"], tpot_p95_s=r["tpot_s"]["p95"], failed=r["failed"]))
    a = json.loads((SPIKE / "20261017-064944_s7-remote.json").read_text())["result"]["rows"]
    for r in a:
        rows.append(dict(path="via Modal (run A)", in_tokens=r["in_tokens"], streams=r["level"], ttft_p50_s=r["ttft_s"]["p50"], ttft_p95_s=r["ttft_s"]["p95"], tpot_p95_s=r["tpot_s"]["p95"], failed=r["failed"]))
    return pd.DataFrame(rows)


def autoscale_series() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Minute-by-minute weekday run of the scaling simulation (same loop as autoscale_sim.simulate) and the spike run against the start time."""
    users = sim.profile_weekday()
    ready, starting, low = 1, [], 0
    gpu_min, rows = 0.0, []
    for t, u in enumerate(users):
        done = [s for s in starting if s[0] <= t]
        starting = [s for s in starting if s[0] > t]
        for _, extra in done:
            ready += extra
        pending = sum(e for _, e in starting)
        have = ready + pending
        want = sim.target_state(u)
        if want > have:
            starting.append((t + sim.START_MIN, want - have))
            pending += want - have
        elif ready in sim.DOWN_USERS and not pending and u <= sim.DOWN_USERS[ready]:
            low += 1
            if low >= sim.DOWN_MIN:
                ready = sim.STATES[sim.STATES.index(ready) - 1]
                low = 0
        else:
            low = 0
        gpu_min += ready + pending
        rows.append(dict(minute=t, users=u, ready=ready, pending=pending, gpus_billed=ready + pending, cost_autoscale=gpu_min / 60 * sim.PRICE_GPU_H,
                         cost_static4=4 * (t + 1) / 60 * sim.PRICE_GPU_H, cost_static1=1 * (t + 1) / 60 * sim.PRICE_GPU_H))
    ts = pd.DataFrame(rows)
    ref = sim.simulate(users)
    assert abs(ts.cost_autoscale.iloc[-1] - ref.cost) < 1e-6, "series differs from autoscale_sim.simulate"
    spike = sim.profile_spike()
    sens = pd.DataFrame(
        [dict(start_min=m, violating_min=sim.simulate(spike, start_min=m).violating_min, worst_over=round(sim.simulate(spike, start_min=m).worst_over, 2)) for m in range(0, 11)]
    )
    return ts, sens


# Hand-copied (note 26 section "Results", 2026-10-15/16). seed 1 ladder; U = 225, SGLang best config; LLM standard attainment
COLOC_LADDER = pd.DataFrame(
    [
        dict(calls_per_s=0.0, standard=0.889, source="24a seed 1", seeds=1),
        dict(calls_per_s=0.2, standard=0.882, source="25a seed 1", seeds=1),
        dict(calls_per_s=1.0, standard=0.870, source="25g", seeds=1),
        dict(calls_per_s=2.0, standard=0.858, source="25e", seeds=1),
        dict(calls_per_s=20.0, standard=0.462, source="25b", seeds=1),
    ]
)
COLOC_CONFIGS = pd.DataFrame(
    [
        dict(config="LLM alone (24a)", mean=0.906, sd=0.017, seeds=3),
        dict(config="+ embedding 0.2/s (25a)", mean=0.904, sd=0.020, seeds=3),
        dict(config="+ embedding + VLM (25c)", mean=0.508, sd=0.028, seeds=3),
        dict(config="VL model, text, SGLang (26a)", mean=0.664, sd=0.069, seeds=3),
        dict(config="VL model, text, vLLM (26c)", mean=0.888, sd=0.0, seeds=1),
    ]
)
# Cold start of one replica (seconds). source column names where each number comes from.
COLD = pd.DataFrame(
    [
        dict(label="benchmark pool, SGLang (note 32)", lo=220, hi=270, kind="no snapshot"),
        dict(label="benchmark pool, vLLM (note 32)", lo=270, hi=420, kind="no snapshot"),
        dict(label="endpoint pool, batch 0 (step 143)", lo=235, hi=235, kind="no snapshot"),
        dict(label="endpoint pool, no snapshot (step 148)", lo=257, hi=257, kind="no snapshot"),
        dict(label="first start, creates the snapshot (step 144)", lo=291, hi=291, kind="snapshot created"),
        dict(label="restore 1 (step 144)", lo=26, hi=26, kind="snapshot restore"),
        dict(label="restore 2 (step 144)", lo=14, hi=14, kind="snapshot restore"),
        dict(label="first chat answered, snapshot, case A (step 148)", lo=60, hi=60, kind="snapshot restore"),
    ]
)

if __name__ == "__main__":
    s2_in_region().to_csv(DATA / "ch08-s2-inregion.csv", index=False)
    s7().to_csv(DATA / "ch08-s7.csv", index=False)
    ts, sens = autoscale_series()
    ts.to_csv(DATA / "ch08-autoscale-weekday.csv", index=False)
    sens.to_csv(DATA / "ch08-autoscale-start-time.csv", index=False)
    COLOC_LADDER.to_csv(DATA / "ch08-coloc-ladder.csv", index=False)
    COLOC_CONFIGS.to_csv(DATA / "ch08-coloc-configs.csv", index=False)
    COLD.to_csv(DATA / "ch08-coldstart.csv", index=False)
    print("wrote ch08-*.csv")

"""Chapter 6 data: attainment per layout and load level, parsed from docs/reports/results-slo-table.md.

Writes docs/report/figures/data/ch06-attainment.csv (one row per layout and load level, all three tiers) and
ch06-edges.csv (edge table, from docs/reports/final-capacity-summary.md). Run (from docs/report/figures/src):
    python ch06_extract.py
The hand-copied tables of the other figures (TTFT per replica group, LoRA, MoE probe) are written by ch06_figs.py
from the constants in that file, each with its note and section.
"""
from __future__ import annotations

import re

import pandas as pd

from style import DATA, REPO

TABLE = REPO / "docs" / "reports" / "results-slo-table.md"
BASE = "sglang; fp8, kv fp8, chunk 256, flashinfer, mixed"

# layout label -> predicate on (gpus, session, config string); order = row order of the summary table
def classify(gpus: str, session: str, cfg: str) -> str | None:
    if gpus == "1xL4":
        return "1xL4" if cfg == BASE and session in {"8a", "12a", "24a", "4e"} else None
    if gpus == "2xL4":
        if "qwen3-30b-a3b" in cfg:
            return "2xL4 MoE 30B-A3B (TP=2)"
        if "PD 1 prefill" in cfg:
            return "2xL4 PD 1P+1D, chunk 2048" if "chunk 2048" in cfg else "2xL4 PD 1P+1D"
        if "TP=2" in cfg:
            return "2xL4 TP=2"
        if "round_robin" in cfg:
            return "2xL4 round robin"
        if "thr 4000" in cfg:
            return "2xL4 length-aware, thr 4000"
        if "length-aware thr 3000" in cfg:
            return "2xL4 length-aware"
    if gpus == "4xL4":
        by_session = {
            "18s": "4xL4 1 long + 3 short",
            "18e": "4xL4 2 long + 2 short", "18g": "4xL4 2 long + 2 short", "18h": "4xL4 2 long + 2 short",
            "18m": "4xL4 2 long + 2 short",
            "18i": "4xL4 2+2 sticky short group",
            "18j": "4xL4 2+2, thr 4000",
            "18k": "4xL4 PD 2P+2D",
            "18n": "4xL4 2+2 admission control",
        }
        return by_session.get(session)
    return None


def cell(text: str) -> tuple[float, float]:
    m = re.match(r"\s*([0-9.]+)(?:\s*±\s*([0-9.]+))?\s*$", text)
    return float(m.group(1)), float(m.group(2)) if m.group(2) else float("nan")


def main() -> None:
    rows = []
    for line in TABLE.read_text().splitlines():
        if not line.startswith("|") or line.startswith("|---") or line.startswith("| session"):
            continue
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        session, gpus, cfg, u, seeds = c[0], c[1], c[2], int(c[3]), c[4]
        layout = classify(gpus, session, cfg)
        if layout is None or u == 1:  # U=1 rows are the empty probe level of a failed search, not a result
            continue
        n = int(gpus[0])
        s, _ = cell(c[5])
        st, sd = cell(c[6])
        r, _ = cell(c[7])
        rows.append(dict(layout=layout, gpus=n, session=session, users=u, seeds=1 if seeds == "-" else len(seeds.split(",")),
                         strict=s, standard=st, standard_sd=sd, relaxed=r, n_req=int(c[9]), n_failed=int(c[10])))
    df = pd.DataFrame(rows)
    df = df.sort_values(["layout", "users", "seeds"]).drop_duplicates(["layout", "users"], keep="last")
    # 4xL4 2+2 at U=1200: seed 1 (18g, 0.925) + seeds 2, 3 (18m) pooled as in final-capacity-summary.md;
    # strict / relaxed means of the 3 seeds from note 16 section 9.6 (0.669, 0.974); n_req = mean of 2037, 1970, 1970
    m = (df.layout == "4xL4 2 long + 2 short") & (df.users == 1200)
    df.loc[m, ["session", "seeds", "strict", "standard", "standard_sd", "relaxed", "n_req"]] = ["18g+18m", 3, 0.669, 0.924, 0.006, 0.974, 1992]
    df["users_per_gpu"] = df.users / df.gpus
    df = df.sort_values(["gpus", "layout", "users"]).reset_index(drop=True)
    df.to_csv(DATA / "ch06-attainment.csv", index=False)
    print(df.to_string())

    # edge table: final-capacity-summary.md "Edge per layout" and "Users per GPU and per $" (hand-copied)
    price = 0.80  # USD per L4 GPU-hour: Modal list price, GPU only (runbook-gpu-session-modal.md); the 1.1 of final-capacity-summary.md is not used
    edges = pd.DataFrame(
        [
            dict(layout="1xL4", gpus=1, holds=225, fails=260),
            dict(layout="2xL4 length-aware", gpus=2, holds=640, fails=800),
            dict(layout="4xL4 2 long + 2 short", gpus=4, holds=1200, fails=1500),
        ]
    )
    edges["per_gpu_holds"] = edges.holds / edges.gpus
    edges["per_gpu_fails"] = edges.fails / edges.gpus
    edges["per_usd_h_holds"] = edges.holds / (edges.gpus * price)
    edges["per_usd_h_fails"] = edges.fails / (edges.gpus * price)
    edges["usd_per_gpu_hour"] = price
    edges.to_csv(DATA / "ch06-edges.csv", index=False)
    print(edges.to_string())


if __name__ == "__main__":
    main()

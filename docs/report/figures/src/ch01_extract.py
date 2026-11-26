"""Chapter 1 data: attainment per load level of the final layouts, parsed from docs/reports/results-slo-table.md.

Writes docs/report/figures/data/ch01-attainment.csv (one row per layout and load level) and ch01-capacity.csv
(copy of the edge table of docs/reports/final-capacity-summary.md). Run:  python3 docs/report/figures/src/ch01_extract.py
"""
from __future__ import annotations

import re

import pandas as pd

from style import DATA, REPO

TABLE = REPO / "docs" / "reports" / "results-slo-table.md"

# (layout, GPUs) -> sessions of the final configuration (SGLang, FP8 weights + FP8 KV, chunk 256, flashinfer, mixed chunk)
SESSIONS = {
    ("1xL4", 1): {"8a", "12a", "24a"},
    ("2xL4 length-aware", 2): {"15c", "15d", "15f"},
    ("4xL4 2 long + 2 short", 4): {"18e", "18g", "18h", "18m"},
}


def cell(text: str) -> tuple[float, float]:
    """'0.906 ± 0.017' -> (0.906, 0.017); '0.956' -> (0.956, nan)."""
    m = re.match(r"\s*([0-9.]+)(?:\s*±\s*([0-9.]+))?\s*$", text)
    return float(m.group(1)), float(m.group(2)) if m.group(2) else float("nan")


def main() -> None:
    rows = []
    for line in TABLE.read_text().splitlines():
        if not line.startswith("|") or line.startswith("|---") or line.startswith("| session"):
            continue
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        session, gpus, config, u, seeds = c[0], c[1], c[2], int(c[3]), c[4]
        for (layout, n), ids in SESSIONS.items():
            if session in ids and "chunk 256" in config:
                mean, sd = cell(c[6])  # standard tier
                strict, _ = cell(c[5])
                relaxed, _ = cell(c[7])
                nseeds = 1 if seeds == "-" else len(seeds.split(","))
                rows.append(dict(layout=layout, gpus=n, session=session, users=u, seeds=nseeds, strict=strict,
                                 standard=mean, standard_sd=sd, relaxed=relaxed))
    df = pd.DataFrame(rows)
    # same load level in several sessions: keep the row with the most seeds
    df = df.sort_values(["layout", "users", "seeds"]).drop_duplicates(["layout", "users"], keep="last")
    # 4xL4 at U=1200: seeds 1 (18g, 0.925) + seeds 2, 3 (18m, 0.918 and 0.929) pooled as in final-capacity-summary.md
    m = (df.layout == "4xL4 2 long + 2 short") & (df.users == 1200)
    df.loc[m, ["session", "seeds", "standard", "standard_sd"]] = ["18g+18m", 3, 0.924, 0.006]
    df = df.sort_values(["gpus", "users"]).reset_index(drop=True)
    df.to_csv(DATA / "ch01-attainment.csv", index=False)
    print(df.to_string())

    cap = pd.DataFrame(
        [
            dict(layout="1xL4", gpus=1, holds=225, fails=260, note="borderline: 3 seeds 0.906 +- 0.017, mean - sd 0.889"),
            dict(layout="2xL4 length-aware", gpus=2, holds=640, fails=800, note="3 seeds 0.931 +- 0.014 holds; 0.894 +- 0.009 fails"),
            dict(layout="4xL4 2 long + 2 short", gpus=4, holds=1200, fails=1500, note="3 seeds 0.924 +- 0.006 holds; 1 seed 0.838 fails"),
        ]
    )
    cap["usd_per_gpu_hour"] = 0.80  # Modal list price of an L4, GPU only (docs/ops/runbook-gpu-session-modal.md, scripts/vendors/modal/accounts.py)
    cap.to_csv(DATA / "ch01-capacity.csv", index=False)


if __name__ == "__main__":
    main()

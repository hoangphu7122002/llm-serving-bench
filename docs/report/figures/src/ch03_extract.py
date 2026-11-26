"""Chapter 3: small aggregate tables from the 49.1 M-row trace, so the figures can be re-drawn without the 353 MB Parquet.

    python3 docs/report/figures/src/ch03_extract.py [/path/to/requests.parquet]

Input : data/traces/requests.parquet (make traces; columns ts, source, kind, in_tok, out_tok, session_id, elapsed_s).
Output: docs/report/figures/data/ch03-*.csv (small). Needs duckdb, numpy.
Every query follows the definitions of src/workload/analysis/s1..s7 (cited in the chapter).
"""
from __future__ import annotations

import sys
from pathlib import Path

import duckdb
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "data"
PARQ = sys.argv[1] if len(sys.argv) > 1 else str(HERE.parents[3] / "data/traces/requests.parquet")
if not Path(PARQ).exists():
    PARQ = "/Users/hoangphu/Triton/data/traces/requests.parquet"
SRC = f"read_parquet('{PARQ}')"
con = duckdb.connect()
OUT.mkdir(exist_ok=True)
SOURCES = ["azure-conv", "azure-code", "burstgpt"]


def save(name: str, header: str, rows) -> None:
    with open(OUT / name, "w") as f:
        f.write(header + "\n")
        for r in rows:
            f.write(",".join(str(x) for x in r) + "\n")
    print("wrote", name)


# ---- 1. exact CDF of prompt / output tokens on a log grid (Step 1)
grid = np.unique(np.round(np.logspace(0, 5.1, 200)).astype(int))
rows = []
for m in ("in_tok", "out_tok"):
    h = con.sql(f"SELECT source, {m} v, count(*) n FROM {SRC} GROUP BY 1, 2 ORDER BY 1, 2").fetchall()
    for s in SOURCES:
        vals = np.array([(v, n) for ss, v, n in h if ss == s])
        cum = np.cumsum(vals[:, 1]) / vals[:, 1].sum()
        for x in grid:
            i = np.searchsorted(vals[:, 0], x, side="right")
            rows.append((s, m, x, 0.0 if i == 0 else round(float(cum[i - 1]), 6)))
save("ch03-cdf.csv", "source,measure,x,cdf", rows)

# ---- 2. 2-D histogram of (prompt, output) on log bins (Step 1)
# edges = unique rounded integers, so no bin is empty by construction at small token counts
ed = np.unique(np.round(np.logspace(0, 5.1, 52)))
rows = []
for s in SOURCES:
    d = con.sql(f"SELECT in_tok, out_tok FROM {SRC} WHERE source='{s}'").fetchnumpy()
    H, _, _ = np.histogram2d(d["in_tok"], d["out_tok"], bins=[ed, ed])
    for i in range(H.shape[0]):
        for j in range(H.shape[1]):
            if H[i, j] > 0:
                rows.append((s, int(ed[i]), int(ed[i + 1]), int(ed[j]), int(ed[j + 1]), int(H[i, j])))
save("ch03-hist2d.csv", "source,in_lo,in_hi,out_lo,out_hi,count", rows)

# ---- 3. concentration: share of prompt tokens carried by the longest x % of requests (Lorenz curve)
rows = []
for s in SOURCES + ["all"]:
    w = "" if s == "all" else f"WHERE source='{s}'"
    h = np.array(con.sql(f"SELECT in_tok v, count(*) n FROM {SRC} {w} GROUP BY 1 ORDER BY 1 DESC").fetchall(), float)
    # requests of equal length are ordered arbitrarily among themselves, so inside a tie group the token share rises
    # linearly with the request share: interpolate between group ends (reading only group ends draws false plateaus)
    req = np.concatenate([[0.0], np.cumsum(h[:, 1]) / h[:, 1].sum()])
    tok = np.concatenate([[0.0], np.cumsum(h[:, 0] * h[:, 1]) / (h[:, 0] * h[:, 1]).sum()])
    for x in np.unique(np.concatenate([np.logspace(-5, 0, 120), [0.01, 0.05, 0.10, 0.25, 0.5]])):
        rows.append((s, round(float(x), 6), round(float(np.interp(x, req, tok)), 6)))
save("ch03-lorenz.csv", "source,top_share_of_requests,share_of_prompt_tokens", rows)

# ---- 4. requests per hour of the trace (Step 4): azure per hour (168 h), burstgpt per hour (2640 h)
rows = con.sql(f"SELECT source, floor(ts/3600)::BIGINT h, count(*) n FROM {SRC} GROUP BY 1, 2 ORDER BY 1, 2").fetchall()
save("ch03-hourly.csv", "source,hour,requests", rows)

# ---- 5. requests per minute inside one 24 h window (day 3 of each trace) (Step 4)
rows = con.sql(
    f"SELECT source, floor(ts/60)::BIGINT m, count(*) n FROM {SRC} "
    f"WHERE ts >= 2*86400 AND ts < 3*86400 GROUP BY 1, 2 ORDER BY 1, 2"
).fetchall()
save("ch03-minutely-day3.csv", "source,minute,requests", rows)

# ---- 6. requests per second inside a 10-minute window (busiest hour of the whole trace for each source) (Step 4)
rows = []
for s in SOURCES:
    t0 = con.sql(
        f"SELECT floor(ts/3600)::BIGINT h FROM {SRC} WHERE source='{s}' "
        f"GROUP BY 1 ORDER BY count(*) DESC LIMIT 1"
    ).fetchall()[0][0] * 3600
    for sec, n in con.sql(
        f"SELECT floor(ts)::BIGINT - {t0} s, count(*) n FROM {SRC} WHERE source='{s}' AND ts >= {t0} AND ts < {t0 + 600} GROUP BY 1 ORDER BY 1"
    ).fetchall():
        rows.append((s, t0, sec, n))
save("ch03-persecond-window.csv", "source,window_start_s,second,requests", rows)

# ---- 7. inter-arrival gaps: log histogram (Step 4)
ed = np.logspace(-4, 3, 71)
rows, stats = [], []
for s in SOURCES:
    g = np.asarray(
        con.sql(
            f"SELECT g FROM (SELECT ts - lag(ts) OVER (ORDER BY ts) g FROM {SRC} WHERE source='{s}') WHERE g IS NOT NULL"
        ).fetchnumpy()["g"],
        float,
    )
    stats.append((s, len(g), round(g.mean(), 6), round(g.std() / g.mean(), 4), round((g == 0).mean(), 6)))
    H, _ = np.histogram(np.maximum(g, 1e-4), bins=ed)  # zero gaps (same timestamp) are drawn at the left edge
    for i, c in enumerate(H):
        rows.append((s, round(ed[i], 6), round(ed[i + 1], 6), int(c), len(g)))
    print(s, "gaps", len(g), "mean", g.mean(), "CV", g.std() / g.mean(), "zero share", (g == 0).mean())
save("ch03-gaps.csv", "source,lo,hi,count,n_total", rows)
save("ch03-gaps-stats.csv", "source,n_gaps,mean_s,cv,zero_share", stats)

# ---- 8. a 40 000-row sample coloured by class (Step 2)
rows = con.sql(
    f"""SELECT source, in_tok, out_tok,
        CASE WHEN source='azure-code' THEN 'code' WHEN in_tok>=2048 AND out_tok<=100 THEN 'rag' ELSE 'chat' END c
        FROM {SRC} USING SAMPLE reservoir(40000 ROWS) REPEATABLE (0)"""
).fetchall()
save("ch03-class-sample.csv", "source,in_tok,out_tok,class", rows)

# ---- 9. class counts by rule + threshold sensitivity (Step 2)
rows = con.sql(
    f"""SELECT t, class, count(*) FROM (SELECT t,
        CASE WHEN source='azure-code' THEN 'code' WHEN in_tok>=t AND out_tok<=100 THEN 'rag' ELSE 'chat' END class
        FROM {SRC}, (VALUES (1024),(2048),(4096)) v(t)) GROUP BY 1, 2 ORDER BY 1, 2"""
).fetchall()
save("ch03-class-threshold.csv", "threshold,class,count", rows)

# ---- 10. think time Z (Step 6): histogram of kept gaps on log bins
con.sql(f"CREATE TEMP TABLE s AS SELECT session_id, ts, elapsed_s FROM {SRC} WHERE session_id IS NOT NULL")
z = np.asarray(
    con.sql(
        """SELECT z FROM (SELECT lead(ts) OVER w - (ts + elapsed_s) z FROM s
           WINDOW w AS (PARTITION BY session_id ORDER BY ts)) WHERE z IS NOT NULL"""
    ).fetchnumpy()["z"],
    float,
)
kept = z[(z >= 0) & (z <= 3600)]
print("Z pairs", len(z), "kept", len(kept), "median", np.median(kept), "p90", np.quantile(kept, 0.9), "mean", kept.mean())
# Z is a whole number of seconds (BurstGPT timestamps and elapsed_s are integers): bin edges sit half-way between integers,
# so every bin holds whole seconds only (plain log edges give empty bins and spikes below 20 s)
ed = np.unique(np.round(np.logspace(0, np.log10(3600), 41))) - 0.5
ed = np.append(ed, 3600.5)
H, _ = np.histogram(np.maximum(kept, 1), bins=ed)  # a gap of 0 s is counted with 1 s (log axis)
save("ch03-think-hist.csv", "lo,hi,count", [(round(ed[i], 3), round(ed[i + 1], 3), int(c)) for i, c in enumerate(H)])

# ---- 11. trace samples per class from its own source (as Step 7), for the spec-vs-trace figure
rows = []
for c, s, cond in (
    ("chat", "azure-conv", "NOT (in_tok>=2048 AND out_tok<=100)"),
    ("rag", "azure-conv", "in_tok>=2048 AND out_tok<=100"),
    ("code", "azure-code", "TRUE"),
):
    for a, b in con.sql(
        f"SELECT in_tok, out_tok FROM (SELECT in_tok, out_tok FROM {SRC} WHERE source='{s}' AND ({cond})) USING SAMPLE reservoir(20000 ROWS) REPEATABLE (0)"
    ).fetchall():
        rows.append((c, a, b))
save("ch03-spec-trace-sample.csv", "class,in_tok,out_tok", rows)

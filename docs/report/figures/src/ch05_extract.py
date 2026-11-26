"""Chapter 5 data extraction: reads results/** (light JSON/Parquet, the SLO table) and writes docs/report/figures/data/ch05-*.csv.

    python3 docs/report/figures/src/ch05_extract.py

Every CSV is a small aggregate that ch05_figs.py draws; hand-copied numbers (from repository notes) are marked in
data/SOURCES.txt. Nothing here talks to a GPU or the network.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import duckdb
import pandas as pd

from style import DATA, REPO

RUNS = REPO / "results" / "runs"
S3 = RUNS / "20261008-2029_session3_backends"
S4 = RUNS / "20261009-1254_session4_quant-cache"
S4C = RUNS / "20261009-1555_session4c_int4"
G2 = REPO / "results" / "g2-baseline-qwen3-4b" / "20260927-151950"
TIERS = ("strict", "standard", "relaxed")


def levels_json(folder: Path, key: str = "U") -> pd.DataFrame:
    rows = []
    for f in sorted(folder.glob(f"{key}=*.json")):
        d = json.loads(f.read_text())
        rows.append({"level": d["users"], "n": d["n"], **{t: d["attainment"][t] for t in TIERS}})
    return pd.DataFrame(rows).sort_values("level").reset_index(drop=True)


# ---------------------------------------------------------------- SLO table (docs/results/results-slo-table.md)
def slo_rows() -> pd.DataFrame:
    """Parse the markdown table written by scripts/analysis/slo_table.py into one row per (session, config, U)."""
    out = []
    pm = re.compile(r"([0-9.]+)(?: ± ([0-9.]+))?")
    for line in (REPO / "docs" / "reports" / "results-slo-table.md").read_text().splitlines():
        if not line.startswith("| ") or line.startswith("| session") or line.startswith("|---"):
            continue
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) != 12:
            continue
        session, gpus, config, u, seeds = c[:5]
        vals = {}
        for t, cell in zip(TIERS, c[5:8]):
            m = pm.match(cell)
            vals[t] = float(m.group(1))
            vals[t + "_sd"] = float(m.group(2)) if m.group(2) else float("nan")
        out.append(dict(session=session, gpus=gpus, config=config, U=int(u), seeds=seeds, **vals, n=float(c[9]), n_failed=int(c[10])))
    return pd.DataFrame(out)


def pick(df: pd.DataFrame, session: str, u: int | None = None) -> pd.DataFrame:
    m = df.session == session
    if u is not None:
        m &= df.U == u
    return df[m]


def main() -> None:
    DATA.mkdir(exist_ok=True)
    slo = slo_rows()
    slo.to_csv(DATA / "ch05-slo-rows.csv", index=False)

    # 1. attainment against C (exactly C requests in flight, Z = 0): bf16 baseline, bf16 best backends, FP8
    parts = []
    for series, folder in (
        ("bf16 triton+pytorch", S3 / "capacity-baseline" / "levels"),
        ("bf16 flashinfer+mixed", S3 / "capacity-best" / "levels"),
        ("FP8 weights+KV", S4 / "capacity-best" / "levels"),
    ):
        d = levels_json(folder)
        d.insert(0, "series", series)
        parts.append(d.rename(columns={"level": "C"}))
    pd.concat(parts).to_csv(DATA / "ch05-capacity-c.csv", index=False)

    # 2. first baseline: synthetic 1000 -> 250 workload, think time 30 s, bf16 (note 04), attainment against U
    g2 = levels_json(G2 / "levels")
    g2.rename(columns={"level": "U"}).to_csv(DATA / "ch05-baseline-synthetic.csv", index=False)

    # 3. probes: fixed concurrency C, 3 sessions
    con = duckdb.connect()
    pr = []
    for sess, f in (("3b", S3 / "probe" / "probe.parquet"), ("4", S4 / "probe" / "probe.parquet"), ("4c", S4C / "probe" / "probe.parquet")):
        d = con.sql(f"select variant, concurrency as C, n, ttft_p50_ms, ttft_p90_ms, tpot_p50_ms, tpot_p90_ms, itl_p99_ms, stall_pct, total_tps, att_strict, att_standard, att_relaxed from '{f}'").df()
        d.insert(0, "session", sess)
        pr.append(d)
    pd.concat(pr).to_csv(DATA / "ch05-probe.csv", index=False)

    # 4. quality pack (n = 50 per kind, seed 0): bf16 reference, bf16-noise, fp8 (SGLang), vllm-fp8 (11a), int4-kvfp8 (4c)
    q11 = json.loads((RUNS / "20261011-2250_session11a_quality-vllm" / "report" / "quality.json").read_text())["labels"]
    q4c = json.loads((S4C / "report" / "quality.json").read_text())["labels"]
    qrows = []
    for lab, d in {**q11, "int4-kvfp8": q4c["int4-kvfp8"]}.items():
        qrows.append({"label": lab, **{k: v for k, v in d.items() if not k.endswith("_n") and k not in ("chat_tokens", "rag_tokens", "code_tokens", "n_rows")}})
    pd.DataFrame(qrows).to_csv(DATA / "ch05-quality.csv", index=False)

    # 5. prefill / decode time split from per-request files (bf16, assistant mix, Z = 0, exactly C in flight; and the
    #    synthetic baseline of note 04)
    split = []
    for series, folder, lv in (
        ("bf16 mix, C=1", S3 / "capacity-baseline" / "levels", "U=1"),
        ("bf16 mix, C=4", S3 / "capacity-baseline" / "levels", "U=4"),
        ("bf16 mix, C=16", S3 / "capacity-baseline" / "levels", "U=16"),
        ("bf16 synthetic, U=1", G2 / "levels", "U=1"),
        ("bf16 synthetic, U=16", G2 / "levels", "U=16"),
        ("bf16 synthetic, U=32", G2 / "levels", "U=32"),
    ):
        f = folder / f"{lv}.parquet"
        d = con.sql(
            f"""select coalesce(klass,'all') as klass, count(*) as n, avg(in_tok) as in_tok, avg(out_tok) as out_tok,
                   avg(token_times[1]-t_send) as ttft_s, avg(token_times[-1]-token_times[1]) as decode_s
                from '{f}' where status='ok' and len(token_times) > 1 group by rollup(klass)"""
        ).df()
        d.insert(0, "series", series)
        split.append(d)
    split = pd.concat(split)
    split["klass"] = split["klass"].fillna("all")
    split.to_csv(DATA / "ch05-split.csv", index=False)

    # 6. TTFT by prompt length on an EMPTY server: FP8 SGLang and vLLM from note 11 / results/analysis/report/strict.txt
    txt = (REPO / "results" / "analysis" / "report" / "strict.txt").read_text()
    blocks = re.split(r"\n(?==== )", txt)
    rows = []
    for b in blocks:
        h = re.match(r"=== (\S+)\s+U=(\d+)\s+n=(\d+)", b)
        if not h or "EMPTY" not in b:
            continue
        run, u = h.group(1), int(h.group(2))
        engine = "vLLM" if "vllm" in run else "SGLang"
        tail = b.split("EMPTY server")[1].split("TTFT miss by bucket")[0]
        for m in re.finditer(r"^(<1k|1-2k|2-4k|>=4k)\s+(\d+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)", tail, re.M):
            rows.append(dict(engine=engine, U=u, bucket=m.group(1), n=int(m.group(2)), ttft_p50=float(m.group(3)), ttft_p90=float(m.group(4)), tpot_p50_ms=float(m.group(5)), run=run))
    pd.DataFrame(rows).to_csv(DATA / "ch05-ttft-length.csv", index=False)
    # 7. best-case throughput (note 21)
    bc = json.loads((RUNS / "20261013-2312_session20a_best-case-l4" / "best-case" / "best-case.json").read_text())["results"]
    rows = []
    for eng, lst in bc.items():
        for r in lst:
            rows.append(dict(engine=eng, C=r["concurrency"], agg_tps=r["agg_tps"], per_stream_tps=r["per_stream_tps"], tpot_p50_ms=r["tpot_p50"] * 1e3, ttft_p50_ms=r["ttft_p50"] * 1e3, ok=r["ok"], failed=r["failed"], short=r["short"]))
    pd.DataFrame(rows).to_csv(DATA / "ch05-best-case.csv", index=False)

    # 8. FP8 weights: bytes per step -> time per step (note 12 table, note 04 / 06)
    pd.DataFrame(
        [
            dict(config="bf16", weights_gb=8, paper_tpot_ms=27.4, measured_tpot_ms=33.9),
            dict(config="FP8", weights_gb=4, paper_tpot_ms=13.8, measured_tpot_ms=21.6),
        ]
    ).to_csv(DATA / "ch05-fp8-floor.csv", index=False)

    # 9. chunk size and flags at U = 450 (levels from the SLO table; misses and gaps hand-copied from notes 07 and 09)
    v450 = [
        # label, session, tier-source row, ttft_miss, tpot_miss, gap_p90_ms   (miss rates / gaps: notes 07 sections 7-10, 09 sections 1 and 7)
        ("SGLang default chunk", "4d", 450, 6.5, 12.9, 617),
        ("SGLang chunk 256", "4e", 450, 13.0, 4.6, 104),
        ("SGLang chunk 512", "4f", 450, 12.0, 13.0, 120),
        ("SGLang chunk 1024", "4g", 450, 9.0, 14.0, 196),
        ("+ torch.compile (chunk 256)", "4h", 450, 22.0, 10.0, None),
        ("+ schedule lpm (chunk 256)", "4i", 450, 17.4, 7.8, 103),
        ("vLLM Marlin FP8, budget 256", "7a", 450, 32.0, 18.5, 111),
        ("vLLM triton FP8, budget 256", "7b", 450, 16.9, 0.8, 90),
        ("vLLM triton FP8, budget 512", "7c", 450, 14.1, 13.6, 123),
    ]
    rows = []
    for label, s, u, tm, pm, gap in v450:
        r = pick(slo, s, u).iloc[0]
        rows.append(dict(label=label, session=s, U=u, strict=r.strict, standard=r.standard, relaxed=r.relaxed, n=r.n, ttft_miss_pct=tm, tpot_miss_pct=pm, gap_p90_ms=gap))
    pd.DataFrame(rows).to_csv(DATA / "ch05-u450-variants.csv", index=False)

    # 12. decode step time against running requests: bf16 (note 04 section 3, server.log "Decode batch") and FP8 + chunk 256
    #     (note 07 section 10, server log of run 4e); hand-copied
    pd.DataFrame(
        [dict(config="bf16 (triton+pytorch)", running=r, step_ms=t) for r, t in ((1, 33.9), (4, 37.2), (8, 44.3), (12, 53.9), (16, 47.9), (29, 61.7))]
        + [dict(config="FP8 + chunk 256", running=r, step_ms=t) for r, t in ((1, 21.4), (3, 29.1), (6, 39.7))]
    ).to_csv(DATA / "ch05-step-time.csv", index=False)

    # 14. TTFT p90 against U on one L4 (note 10 section 1 table; vLLM U=450 from run 7b, note 09 section 7); hand-copied
    rows = []
    for u, a, b in ((150, 1.36, 1.37), (225, 1.23, 1.21), (300, 1.90, 1.46), (450, 1.64, 2.01), (600, 2.74, 2.14), (750, 13.6, 7.50), (900, 40.3, 14.3)):
        rows += [dict(engine="SGLang", U=u, ttft_p90_s=a), dict(engine="vLLM", U=u, ttft_p90_s=b)]
    pd.DataFrame(rows).to_csv(DATA / "ch05-ttft-p90-u.csv", index=False)
    print("wrote ch05-*.csv")


if __name__ == "__main__":
    main()

"""Chapter 9 data: reads results/** (levels JSON, report.md, the SLO table) and writes docs/report/figures/data/ch09-*.csv.

    python3 docs/report/figures/src/ch09_extract.py

Every CSV is a small aggregate that ch09_figs.py draws. Hand-copied numbers (from repository notes) are listed in
data/SOURCES.txt. Nothing here talks to a GPU, Modal or AWS.
"""
from __future__ import annotations

import json
import re

import duckdb
import numpy as np
import pandas as pd
import yaml

from style import DATA, REPO

RUNS = REPO / "results" / "runs"
TIERS = ("strict", "standard", "relaxed")
SLO = yaml.safe_load((REPO / "configs" / "slo.yaml").read_text())
TABLE = REPO / "docs" / "reports" / "results-slo-table.md"

# final configuration: SGLang, FP8 weights + FP8 KV, chunk 256, flashinfer, mixed chunk
FINAL = {
    "1xL4": {"8a", "12a", "24a", "4e"},
    "2xL4": {"15c", "15d", "15f"},
    "4xL4": {"18e", "18g", "18h", "18m"},
}
GPUS = {"1xL4": 1, "2xL4": 2, "4xL4": 4}


def run_dir(sid: str):
    d = sorted(RUNS.glob(f"*_session{sid}_*"))
    return d[0] if d else None


def cell(text: str):
    m = re.match(r"\s*([0-9.]+)(?:\s*±\s*([0-9.]+))?\s*$", text)
    return float(m.group(1)), (float(m.group(2)) if m.group(2) else float("nan"))


def table_rows() -> pd.DataFrame:
    rows = []
    for line in TABLE.read_text().splitlines():
        if not line.startswith("| ") or line.startswith("| session") or line.startswith("|---"):
            continue
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) != 12:
            continue
        session, gpus, config, u, seeds = c[:5]
        r = dict(session=session, gpus=gpus, config=config, users=int(u), seeds=1 if seeds == "-" else len(seeds.split(",")))
        for t, x in zip(TIERS, c[5:8]):
            r[t], r[t + "_sd"] = cell(x)
        r["n_req"] = float(c[9])
        r["n_failed"] = int(c[10])
        rows.append(r)
    return pd.DataFrame(rows)


def final_curves(tab: pd.DataFrame) -> pd.DataFrame:
    """Attainment per load level of the final layouts; same level in several sessions keeps the row with most seeds."""
    keep = []
    for lay, ids in FINAL.items():
        d = tab[(tab.gpus == lay) & tab.session.isin(ids) & tab.config.str.contains("chunk 256") & ~tab.config.str.contains("PD|TP=|LoRA|sidecar|model qwen3")].copy()
        d = d[~d.config.str.contains("thr 4000")]
        d["layout"] = lay
        keep.append(d)
    d = pd.concat(keep)
    d = d.sort_values(["layout", "users", "seeds"]).drop_duplicates(["layout", "users"], keep="last")
    # 4xL4 at 1,200: seed 1 (18g) + seeds 2, 3 (18m) pooled from the three level files
    seeds = per_seed()
    s = seeds[(seeds.layout == "4xL4") & (seeds.users == 1200)]
    m = (d.layout == "4xL4") & (d.users == 1200)
    for t in TIERS:
        d.loc[m, t] = s[t].mean()
        d.loc[m, t + "_sd"] = s[t].std(ddof=1)
    d.loc[m, ["session", "seeds"]] = ["18g+18m", 3]
    d["gpu_count"] = d.layout.map(GPUS)
    d["per_gpu"] = d.users / d.gpu_count
    # pass rule of Section 1.2 (mean - sd for several seeds, mean for one)
    for t in TIERS:
        score = d[t] - d[t + "_sd"].fillna(0)
        d[t + "_score"] = score
        d[t + "_pass"] = score >= 0.90
    return d.sort_values(["gpu_count", "users"]).reset_index(drop=True)


def per_seed() -> pd.DataFrame:
    """One row per seed of every multi-seed level of the final layouts (and vLLM 12b), from levels/*.json."""
    spec = [("24a", "1xL4", "SGLang"), ("12a", "1xL4", "SGLang"), ("15d", "2xL4", "SGLang"), ("15f", "2xL4", "SGLang"),
            ("18g", "4xL4", "SGLang"), ("18m", "4xL4", "SGLang"), ("12b", "1xL4", "vLLM")]
    rows = []
    for sid, lay, eng in spec:
        rd = run_dir(sid)
        for f in sorted((rd / "validate" / "levels").glob("*U=*.json")):
            if f.name.startswith("gpu_"):
                continue
            d = json.loads(f.read_text())
            seed = d.get("seed", 1)
            rows.append(dict(session=sid, layout=lay, engine=eng, users=d["users"], seed=seed, n=d["n"], window_s=d["window_s"],
                             total_tps=d["total_tps"], lag_p99=d["client_lag_p99_ms"], **{t: d["attainment"][t] for t in TIERS}))
    df = pd.DataFrame(rows)
    # keep 3-seed levels only (18g contributes seed 1 of 1,200, 18m seeds 2 and 3)
    cnt = df.groupby(["layout", "engine", "users"]).seed.nunique()
    ok = cnt[cnt >= 3].index
    df = df[df.set_index(["layout", "engine", "users"]).index.isin(ok)]
    return df.sort_values(["layout", "engine", "users", "seed"]).reset_index(drop=True)


def class_tables() -> pd.DataFrame:
    """Per-class attainment (mean +- sd over seeds) from the report.md of runs that have one."""
    rows = []
    for sid, lay, eng in [("12a", "1xL4", "SGLang"), ("12b", "1xL4", "vLLM"), ("15f", "2xL4", "SGLang"), ("18m", "4xL4", "SGLang")]:
        txt = (run_dir(sid) / "report" / "report.md").read_text()
        blk = txt.split("### Attainment per class")[1].split("###")[0]
        for line in blk.splitlines():
            c = [x.strip() for x in line.strip().strip("|").split("|")]
            if len(c) == 5 and c[0].isdigit():
                r = dict(session=sid, layout=lay, engine=eng, users=int(c[0]), tier=c[1])
                for k, x in zip(("chat", "rag", "code"), c[2:]):
                    m, s = cell(x)
                    r[k], r[k + "_sd"] = m, s
                rows.append(r)
    return pd.DataFrame(rows)


def direct_vs_gateway() -> pd.DataFrame:
    """bf16 SGLang (Triton, PyTorch sampler) on one L4, assistant mix, C requests held in flight, no think time
    (session 3 capacity-baseline): TTFT, TPOT and attainment, and the attainment if every TTFT were longer by an
    entry overhead (modelled shift)."""
    base = RUNS / "20261008-2029_session3_backends" / "capacity-baseline" / "levels"
    con = duckdb.connect()
    lim = {t: SLO["tiers"][t] for t in TIERS}
    rows = []
    for c in (1, 2, 3, 4, 8, 12):
        df = con.sql(f"select klass, token_times[1]-t_send as ttft, (token_times[len(token_times)]-token_times[1])/nullif(len(token_times)-1,0) as tpot, in_tok, status from '{base}/U={c}.parquet'").df()
        ok = df[df.status == "ok"]
        r = dict(c=c, n=len(df), ttft_p50=ok.ttft.median(), ttft_p95=ok.ttft.quantile(0.95), tpot_p50=ok.tpot.median() * 1000, mean_in_tok=df.in_tok.mean())
        for t in TIERS:
            L = lim[t]
            ttft_lim = ok.klass.map(lambda k: L["ttft_by_class"].get(k, L["ttft_s"])).to_numpy()
            for shift in (0.0, 0.13, 0.31, 0.49):
                good = ((ok.ttft.to_numpy() + shift <= ttft_lim) & ~(ok.tpot.to_numpy() > L["tpot_s"])).sum()
                r[f"{t}_shift{shift}"] = good / len(df)
        rows.append(r)
    return pd.DataFrame(rows)


def edge_rates(curves: pd.DataFrame) -> pd.DataFrame:
    """Measured request rate and output-token rate at the standard edge of each layout (levels JSON of the edge level)."""
    ps = per_seed()
    rows = []
    for lay, u in (("1xL4", 225), ("1xL4", 260), ("2xL4", 640), ("4xL4", 1200)):
        d = ps[(ps.layout == lay) & (ps.users == u) & (ps.engine == "SGLang")]
        rows.append(dict(layout=lay, users=u, seeds=len(d), req_per_s=float((d.n / d.window_s).mean()), tok_per_s=float(d.total_tps.mean()),
                         req_per_s_per_gpu=float((d.n / d.window_s).mean() / GPUS[lay])))
    # L40S, run 10a at 1,434 and vLLM 10b at 1,602 (one seed each)
    for sid, u, eng in (("10a", 1434, "SGLang"), ("10b", 1602, "vLLM")):
        d = json.loads((run_dir(sid) / "validate" / "levels" / f"U={u}.json").read_text())
        rows.append(dict(layout=f"1xL40S {eng}", users=u, seeds=1, req_per_s=d["n"] / d["window_s"], tok_per_s=d["total_tps"], req_per_s_per_gpu=d["n"] / d["window_s"]))
    return pd.DataFrame(rows)


def l40s_rows(tab: pd.DataFrame) -> pd.DataFrame:
    d = tab[(tab.gpus == "1xL40S") & tab.session.isin({"9a", "10a", "9b", "10b"})].copy()
    d["engine"] = np.where(d.session.isin({"9a", "10a"}), "SGLang", "vLLM")
    return d.sort_values(["engine", "users"])[["engine", "session", "users", "strict", "standard", "relaxed", "n_req"]]


def ablation(tab: pd.DataFrame) -> pd.DataFrame:
    """Change of standard attainment (points) against a reference at the same load: values from the SLO table."""
    def std(sid, users, gpus=None, cfg=None, seeds=None):
        d = tab[(tab.session == sid) & (tab.users == users)]
        if gpus:
            d = d[d.gpus == gpus]
        if cfg:
            d = d[d.config.str.contains(cfg, regex=False)]
        if seeds:
            d = d[d.seeds == seeds]
        assert len(d) == 1, (sid, users, cfg, len(d))
        return float(d.standard.iloc[0])

    items = [
        # panel, label, treated (session, U, cfg), reference (session, U, cfg), note
        ("single", "chunk 256 (against default chunk), U=450", ("4e", 450, "1xL4", None), ("4d", 450, "1xL4", None)),
        ("single", "chunk 512 (against default chunk), U=450", ("4f", 450, "1xL4", None), ("4d", 450, "1xL4", None)),
        ("single", "chunk 1,024 (against default chunk), U=450", ("4g", 450, "1xL4", None), ("4d", 450, "1xL4", None)),
        ("single", "torch.compile (against chunk 256), U=450", ("4h", 450, "1xL4", None), ("4e", 450, "1xL4", None)),
        ("single", "lpm schedule (against chunk 256), U=450", ("4i", 450, "1xL4", None), ("4e", 450, "1xL4", None)),
        ("single", "prefix cache on (against off), U=498", ("4/cache-on", 498, "1xL4", None), ("4/cache-off", 498, "1xL4", None)),
        ("single", "HiCache 8 GB host (against cache on), U=498", ("4/cache-hicache", 498, "1xL4", None), ("4/cache-on", 498, "1xL4", None)),
        ("single", "16 LoRA adapters, rank 16, Zipf, U=225", ("13a", 225, "1xL4", None), ("8a", 225, "1xL4", None)),
        ("single", "embedding sidecar 1 call/s, U=225", ("25g", 225, "1xL4", None), ("24a", 225, "1xL4", None)),
        ("single", "embedding sidecar 20 calls/s, U=225", ("25b", 225, "1xL4", None), ("24a", 225, "1xL4", None)),
        ("single", "vLLM default FP8 path (against Triton linear), U=450", ("7a", 450, "1xL4", None), ("7b", 450, "1xL4", None)),
        ("layout", "TensorRT-LLM (against vLLM, 3 seeds), U=320", ("19b", 320, "1xL4", None), ("12b", 320, "1xL4", None)),
        ("layout", "round robin (against length-aware), 2xL4 U=800", ("15a", 800, "2xL4", None), ("15f", 800, "2xL4", None)),
        ("layout", "threshold 4,000 (against 3,000), 2xL4 U=800", ("15e", 800, "2xL4", None), ("15c", 800, "2xL4", None)),
        ("layout", "TP=2 (against length-aware), 2xL4 U=800", ("15b", 800, "2xL4", None), ("15f", 800, "2xL4", None)),
        ("layout", "PD 1P+1D (against length-aware), 2xL4 U=520", ("16d", 520, "2xL4", None), ("15d", 520, "2xL4", None)),
        ("layout", "sticky routing (against least-loaded), 4xL4 U=1,500", ("18i", 1500, "4xL4", None), ("18h", 1500, "4xL4", None)),
        ("layout", "admission control (against none), 4xL4 U=1,500", ("18n", 1500, "4xL4", None), ("18h", 1500, "4xL4", None)),
        ("layout", "PD 2P+2D (against least-loaded), 4xL4 U=1,500", ("18k", 1500, "4xL4", None), ("18h", 1500, "4xL4", None)),
    ]
    rows = []
    for panel, label, (s1, u1, g1, c1), (s2, u2, g2, c2) in items:
        a = tab[(tab.session == s1) & (tab.users == u1) & (tab.gpus == g1)]
        b = tab[(tab.session == s2) & (tab.users == u2) & (tab.gpus == g2)]
        # 18i has two rows at 1,500 (sticky 18i is one config; the 18i row of 1,200 does not exist): take the 1,500 row
        assert len(a) >= 1 and len(b) >= 1, (label, len(a), len(b))
        a, b = a.iloc[0], b.iloc[0]
        rows.append(dict(panel=panel, label=label, treated=a.standard, reference=b.standard, delta_pts=(a.standard - b.standard) * 100,
                         treated_run=f"{s1}", reference_run=f"{s2}", treated_seeds=a.seeds, reference_seeds=b.seeds))
    return pd.DataFrame(rows)


def mix_cost() -> pd.DataFrame:
    """Modelled GPU time per request (calibrated FP8 L4, decode batch 16) for the request mixes of configs/workloads/*.yaml,
    from the class means of the traces (ch03-pd-shares.csv) and the per-token costs of ch03-pd-costs.csv (Chapter 3, Table 3.x)."""
    sh = pd.read_csv(DATA / "ch03-pd-shares.csv")
    co = pd.read_csv(DATA / "ch03-pd-costs.csv")
    sh = sh[(sh.variant == "fp8-calibrated") & sh["class"].isin(["chat", "rag", "code"])].set_index("class")
    co = co[co.variant == "fp8-calibrated"].set_index("class")
    per = {}
    for k in ("chat", "rag", "code"):
        p_tok = sh.loc[k, "prompt_tokens"] / sh.loc[k, "requests"]
        o_tok = sh.loc[k, "output_tokens"] / sh.loc[k, "requests"]
        per[k] = dict(prompt=p_tok, output=o_tok, ms=p_tok * co.loc[k, "prefill_ms_per_tok"] + o_tok * co.loc[k, "decode_ms_per_tok"])
    mixes = {"code 0 %": (0.851, 0.149, 0.0), "assistant-mix (10 % code)": (0.766, 0.134, 0.10), "code 30 %": (0.596, 0.104, 0.30)}
    rows = []
    for name, (a, b, c) in mixes.items():
        ms = a * per["chat"]["ms"] + b * per["rag"]["ms"] + c * per["code"]["ms"]
        pre = a * per["chat"]["prompt"] + b * per["rag"]["prompt"] + c * per["code"]["prompt"]
        rows.append(dict(mix=name, chat=a, rag=b, code=c, mean_prompt_tok=pre, gpu_ms_per_request=ms))
    d = pd.DataFrame(rows)
    d["relative_to_base"] = d.gpu_ms_per_request / d.loc[d.mix.str.startswith("assistant"), "gpu_ms_per_request"].iloc[0]
    print({k: {kk: round(vv, 1) for kk, vv in v.items()} for k, v in per.items()})
    return d


def main() -> None:
    tab = table_rows()
    cur = final_curves(tab)
    cur.to_csv(DATA / "ch09-curves.csv", index=False)
    print(cur[["layout", "session", "users", "seeds", "strict", "standard", "standard_sd", "relaxed", "relaxed_sd", "standard_pass", "relaxed_pass", "per_gpu"]].to_string())

    ps = per_seed()
    ps.to_csv(DATA / "ch09-per-seed.csv", index=False)
    print(ps.to_string())

    cl = class_tables()
    cl.to_csv(DATA / "ch09-class.csv", index=False)
    print(cl.to_string())

    dg = direct_vs_gateway()
    dg.to_csv(DATA / "ch09-direct-bf16.csv", index=False)
    print(dg.round(3).to_string())

    er = edge_rates(cur)
    er.to_csv(DATA / "ch09-edge-rates.csv", index=False)
    print(er.to_string())

    l40 = l40s_rows(tab)
    l40.to_csv(DATA / "ch09-l40s.csv", index=False)
    print(l40.to_string())

    mc = mix_cost()
    mc.to_csv(DATA / "ch09-mix.csv", index=False)
    print(mc.round(3).to_string())

    ab = ablation(tab)
    ab.to_csv(DATA / "ch09-ablation.csv", index=False)
    print(ab.round(2).to_string())

    # relaxed edge per layout: highest measured level that passes the rule
    for lay in ("1xL4", "2xL4", "4xL4"):
        for t in TIERS:
            p = cur[(cur.layout == lay) & cur[t + "_pass"]]
            print(lay, t, "holds", p.users.max() if len(p) else None)


if __name__ == "__main__":
    main()

"""Chapter 7 data: the HiCache 64 GB run (Step 158), KV bytes per token, pool sizes, simulation table, PD time budget.

Writes docs/report/figures/data/ch07-*.csv. Run (from docs/report/figures/src):
    python ch07_extract.py
The two run folders (plans 29a / 29b) are not tracked in git; the script looks in results/runs/ of this checkout and then
of the main checkout (git common dir). Hand-copied tables carry their note and section in the comments.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import duckdb
import pandas as pd

from style import DATA, REPO

RADIX = "20261023-1225_session29a_one-l4-hicache-radix"
HICACHE = "20261023-1225_session29b_one-l4-hicache-64"
PREFILL_MS = 0.2  # note 20 / configs/kv_reuse.yaml: prefill_s_per_tok = 0.0002 (measured 0.197, note 12)


def run_dir(name: str) -> Path:
    cands = [REPO / "results" / "runs" / name]
    common = subprocess.run(["git", "rev-parse", "--git-common-dir"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    if common:
        cands.append((REPO / common).resolve().parent / "results" / "runs" / name)
    for c in cands:
        if c.exists():
            return c
    raise FileNotFoundError(name)


def hicache_rows() -> pd.DataFrame:
    rows = []
    for variant, name in (("radix only", RADIX), ("HiCache 64 GB", HICACHE)):
        lv = run_dir(name) / "validate" / "levels"
        for u in (260, 520):
            j = json.loads((lv / f"rep1_U={u}.json").read_text())
            pq = lv / f"rep1_U={u}.parquet"
            df = duckdb.sql(f"select in_tok, cached_tok from read_parquet('{pq}')").df()
            assert len(df) == j["n"], (len(df), j["n"])
            uncached = float((df.in_tok - df.cached_tok.clip(lower=0)).sum())
            w = j["window_s"]
            rows.append(dict(
                variant=variant, users=u, seed=1, n=j["n"], window_s=round(w, 1),
                hit=j["prefix_hit"], busy=uncached * PREFILL_MS / 1000 / w,
                strict=j["attainment"]["strict"], standard=j["attainment"]["standard"], relaxed=j["attainment"]["relaxed"],
                mean_prompt_tok=float(df.in_tok.mean()), uncached_tok_per_s=uncached / w, prompt_tok_per_s=float(df.in_tok.sum()) / w,
            ))
    out = pd.DataFrame(rows)
    out.to_csv(DATA / "ch07-hicache.csv", index=False)
    return out


def kv_bytes() -> None:
    # bytes per token = 2 x layers x kv_heads x head_dim x bytes. Qwen3-4B: configs/kv_reuse.yaml (73,728 B FP8).
    # Other models: layers / heads from the config.json files named in docs/notes/41-kv-frameworks.md section 5.2 (computed).
    rows = [
        ("Qwen3-4B (this study)", "GQA", 36, 8, 128, 2),
        ("Qwen3-4B (this study)", "GQA", 36, 8, 128, 1),
        ("Mistral-7B-v0.1", "GQA", 32, 8, 128, 2),
        ("Qwen3-32B", "GQA", 64, 8, 128, 2),
    ]
    out = [dict(model=m, attention=a, layers=L, kv_heads=h, head_dim=d, bytes_per_element=b, bytes_per_token=2 * L * h * d * b) for m, a, L, h, d, b in rows]
    # MLA (DeepSeek-V3): L x (kv_lora_rank + qk_rope_head_dim) x bytes, no factor 2 (note 41 section 5.2)
    out.append(dict(model="DeepSeek-V3", attention="MLA", layers=61, kv_heads=0, head_dim=0, bytes_per_element=2, bytes_per_token=61 * (512 + 64) * 2))
    # Qwen3-Next-80B-A3B: 12 full-attention layers, 2 KV heads, head_dim 256 (note 41 section 5.2); fixed DeltaNet state not counted
    out.append(dict(model="Qwen3-Next-80B-A3B", attention="hybrid", layers=12, kv_heads=2, head_dim=256, bytes_per_element=2, bytes_per_token=2 * 12 * 2 * 256 * 2))
    pd.DataFrame(out).to_csv(DATA / "ch07-kv-bytes.csv", index=False)


def pools() -> None:
    bpt = 73728
    gpu = 200084  # server.log of plan 29a: "#tokens: 200084" (29b: 200085)
    host64 = 868056  # server.log of plan 29b: "kv hierarchical KV host pool: 868056 tokens, 64.00 GB"
    host8 = int(8e9 // bpt)  # note 20: 8 GB = about 108 k tokens
    traffic = 841  # note 20 section 2: new KV traffic at U=260, tokens per second
    rows = [
        dict(pool="GPU pool (1 x L4, FP8)", tokens=gpu, gb=gpu * bpt / 1e9, minutes_at_u260=gpu / traffic / 60),
        dict(pool="host 8 GB (note 07 run)", tokens=host8, gb=8.0, minutes_at_u260=host8 / traffic / 60),
        dict(pool="host 64 GB (plan 29b)", tokens=host64, gb=host64 * bpt / 1e9, minutes_at_u260=host64 / traffic / 60),
    ]
    pd.DataFrame(rows).to_csv(DATA / "ch07-pools.csv", index=False)


def simulation() -> None:
    # note 20 section 3a (1 x L4, steady state, 60 min warm-up + 60 min window, page 16, mean of 3 seeds), write-through host pool.
    # columns: host GB, U, hit %, prefill busy
    rows = [
        (0, 260, 31.0, 0.231), (16, 260, 32.1, 0.227), (32, 260, 40.7, 0.199), (64, 260, 47.7, 0.176), (128, 260, 51.9, 0.162),
        (0, 520, 21.6, 0.531), (16, 520, 22.7, 0.523), (32, 520, 32.0, 0.462), (64, 520, 40.5, 0.405), (128, 520, 47.3, 0.360),
    ]
    df = pd.DataFrame(rows, columns=["host_gb", "users", "hit_pct", "busy"])
    base = df[df.host_gb == 0].set_index("users").busy
    df["busy_change_pct"] = [(b / base[u] - 1) * 100 for u, b in zip(df.users, df.busy)]
    df.to_csv(DATA / "ch07-sim-offload.csv", index=False)
    # note 20 section 3e (bench window, page 1, seed 0): prediction for a measured level, 64 GB, by warm-up
    pr = pd.DataFrame([
        ("1xL4 U260", 5, 16.9, 25.2, -10), ("1xL4 U260", 20, 22.9, 35.8, -16), ("1xL4 U260", 60, 24.7, 41.1, -21),
        ("1xL4 U520", 5, 15.1, 25.4, -12), ("1xL4 U520", 60, 17.8, 36.8, -23),
    ], columns=["case", "warmup_min", "hit_gpu_only_pct", "hit_host64_pct", "busy_change_pct"])
    pr.to_csv(DATA / "ch07-prediction.csv", index=False)


def pd_budget() -> None:
    # One 2,004-token prompt, FP8 KV 73,728 B/token = 147.8 MB = 141 MiB (note 18 section 7.2; Chapter 6).
    kv = 2004 * 73728
    rows = [
        ("prefill on an empty L4 (0.197 ms/token)", 2004 * 0.197, "modelled from the measured speed (note 12 section 4)"),
        ("KV copy at PCIe peak 25 GB/s", kv / 25e9 * 1e3, "modelled: configs/hardware.yaml"),
        ("KV copy at 12.7 GB/s (GPU to host probe)", kv / 12.7e9 * 1e3, "modelled from probe, note 19 section 10.1"),
        ("KV copy at 5.83 GB/s (GPU 0 to GPU 1 probe)", kv / 5.83e9 * 1e3, "modelled from probe, note 19 section 10.1"),
        ("transfer seen at the router, run 16d", 30.0, "measured, note 18 section 7.2 (about 0.03 s)"),
        ("median wait for prefill, U=400-520, low", 900.0, "measured, note 18 section 7.2"),
        ("median wait for prefill, U=400-520, high", 4000.0, "measured, note 18 section 7.2"),
        ("median wait for prefill, U>=800, low", 85000.0, "measured, note 18 section 7.2"),
        ("median wait for prefill, U>=800, high", 315000.0, "measured, note 18 section 7.2"),
    ]
    pd.DataFrame(rows, columns=["item", "ms", "kind"]).to_csv(DATA / "ch07-pd-budget.csv", index=False)


def main() -> None:
    h = hicache_rows()
    print(h.round(4).to_string())
    kv_bytes()
    pools()
    simulation()
    pd_budget()


if __name__ == "__main__":
    main()

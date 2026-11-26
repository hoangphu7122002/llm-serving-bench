"""Helpers of the session notebooks (docs/notebooks/session*.ipynb): read a session's results, run a mini probe.

Every notebook has two halves:
  results  CPU: the session's own files (results/…, or the HF runs repo after `make runs-pull`) → tables, plots
  replay   GPU: the same experiment, small (few levels, short windows) — only when RUN_GPU = True, on the Studio L4

A mini probe = the real `cli.probe` (same engine, workload, metrics) on a generated experiment YAML; its outputs go
to results/notebooks/<name>/ (git-ignored). Cost on 1×L4: ~1.5 min per engine start + (warmup + window) per level.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import polars as pl
import yaml

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
NB_RESULTS = RESULTS / "notebooks"
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

PROBE_COLS = ["variant", "concurrency", "n", "ttft_p50_ms", "tpot_p50_ms", "itl_p99_ms", "att_strict",
              "att_standard", "att_relaxed", "total_tps"]


def find_run(pattern: str) -> Path | None:
    """Newest results/runs/<pattern> directory (e.g. '*_session3_backends'), or None."""
    runs = sorted((RESULTS / "runs").glob(pattern))
    return runs[-1] if runs else None


def read_json(path: Path) -> dict | list:
    return json.loads(Path(path).read_text())


def levels(run_dir: Path) -> pl.DataFrame:
    """One row per users level of a capacity run (levels/U=*.json): users, attainment per tier, n, tokens/s."""
    rows = []
    for f in sorted(Path(run_dir, "levels").glob("U=*.json"), key=lambda p: int(p.stem[2:])):
        r = read_json(f)
        rows.append({"users": r["users"], **{f"att_{k}": v for k, v in r["attainment"].items()},
                     "n": r["n"], "total_tps": r.get("total_tps")})
    return pl.DataFrame(rows)


def probe_table(df: pl.DataFrame) -> pl.DataFrame:
    """The columns worth reading of a probe.parquet, rounded."""
    cols = [c for c in PROBE_COLS if c in df.columns]
    out = df.filter(pl.col("status") == "ok") if "status" in df.columns else df
    return out.select(cols).with_columns(pl.selectors.float().round(3))


def plot_probe(df: pl.DataFrame, title: str = "", tier: str = "standard"):
    """TPOT p50 and attainment of one tier vs concurrency C, one line per variant."""
    import matplotlib.pyplot as plt

    df = df.filter(pl.col("status") == "ok") if "status" in df.columns else df
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6))
    for (variant,), g in df.sort("concurrency").group_by("variant", maintain_order=True):
        a.plot(g["concurrency"], g["tpot_p50_ms"], marker="o", label=variant)
        b.plot(g["concurrency"], g[f"att_{tier}"], marker="o", label=variant)
    a.set(xlabel="requests in flight C", ylabel="TPOT p50 (ms)", xscale="log", title="time per output token")
    b.axhline(0.9, ls="--", c="grey")
    b.set(xlabel="requests in flight C", ylabel=f"{tier} attainment", xscale="log", ylim=(0, 1.05),
          title=f"{tier} SLO met (≥ 0.9 passes)")
    b.legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_levels(df: pl.DataFrame, title: str = "", x: str = "users", xlabel: str | None = None):
    """Attainment of the three tiers vs users (a capacity search's levels / summary.parquet)."""
    import matplotlib.pyplot as plt

    df = df.rename({c: c.replace("attainment_", "att_") for c in df.columns}).sort(x)
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for tier in ("strict", "standard", "relaxed"):
        ax.plot(df[x], df[f"att_{tier}"], marker="o", label=tier)
    ax.axhline(0.9, ls="--", c="grey")
    ax.set(xlabel=xlabel or x, ylabel="share of requests within SLO", ylim=(0, 1.05), title=title)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_tails(df: pl.DataFrame, title: str = ""):
    """TTFT p50 and ITL p99 (prefill stalls) vs C, one line per variant (probe.parquet)."""
    import matplotlib.pyplot as plt

    df = df.filter(pl.col("status") == "ok") if "status" in df.columns else df
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6))
    for (variant,), g in df.sort("concurrency").group_by("variant", maintain_order=True):
        a.plot(g["concurrency"], g["ttft_p50_ms"], marker="o", label=variant)
        b.plot(g["concurrency"], g["itl_p99_ms"], marker="o", label=variant)
    a.set(xlabel="requests in flight C", ylabel="TTFT p50 (ms)", xscale="log", yscale="log", title="time to first token")
    b.set(xlabel="requests in flight C", ylabel="ITL p99 (ms)", xscale="log", title="worst gaps between tokens")
    b.legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


# ---- GPU replay ------------------------------------------------------------------------------------------


def engine_python() -> str:
    """The staged SGLang venv's python on the Studio (scripts/vendors/lightning/stage_env.sh)."""
    if os.environ.get("ENGINE_PYTHON"):
        return os.environ["ENGINE_PYTHON"]
    out = subprocess.run(["bash", "scripts/vendors/lightning/stage_env.sh"], cwd=ROOT, check=True,
                         capture_output=True, text=True).stdout.strip().splitlines()[-1]
    os.environ["ENGINE_PYTHON"] = out
    return out


def mini_probe(name: str, variants: dict, *, concurrency=(1, 4, 8), workload="workloads/specs/assistant-mix.yaml",
               sampling=None, engine_args=None, model="qwen3-4b", engine="sglang-default", warmup_s=10, measure_s=30, min_requests=20,
               max_measure_s=60, fresh=False) -> pl.DataFrame:
    """Run `cli.probe` on a small generated experiment; returns its probe.parquet. Resumes unless fresh=True."""
    run_dir = NB_RESULTS / name
    exp = {
        "name": f"nb-{name}",
        "model": model,
        "engine": engine,  # preset name, or an inline dict (tests: the fake engine)
        "engine_args": engine_args or {},
        "workload": workload,
        "prompts": "corpus",
        "sampling": sampling or {"temperature": 0},
        "probe": {"concurrency": list(concurrency), "warmup_s": warmup_s, "measure_s": measure_s,
                  "min_requests": min_requests, "max_measure_s": max_measure_s},
        "variants": variants,
        "seed": 0,
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    if fresh:
        (run_dir / "probe.parquet").unlink(missing_ok=True)
    cfg = run_dir / "experiment.yaml"
    cfg.write_text(yaml.safe_dump(exp, sort_keys=False))
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "ENGINE_PYTHON": engine_python() if isinstance(engine, str) else sys.executable,
           "BENCH_RESULTS_DIR": str(NB_RESULTS)}
    cmd = [sys.executable, "-m", "cli.probe", str(cfg), "--run-dir", str(run_dir)]
    print("$", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    return pl.read_parquet(run_dir / "probe.parquet")


def run_case(session: str, case: str, variant: dict | None = None, **kw) -> pl.DataFrame:
    """One experiment case = one variant, a few levels, short windows (one notebook cell, ~2–4 min on an L4)."""
    kw = {"warmup_s": 5, "measure_s": 20, "min_requests": 10, "max_measure_s": 40, **kw}
    df = mini_probe(f"{session}-{case}", {case: variant or {}}, **kw)
    return probe_table(df)


def collect(session: str) -> pl.DataFrame:
    """Every case of one notebook run so far (results/notebooks/<session>-*/probe.parquet), in one table."""
    parts = [pl.read_parquet(f) for f in sorted(NB_RESULTS.glob(f"{session}-*/probe.parquet"))]
    return pl.concat(parts, how="diagonal_relaxed") if parts else pl.DataFrame()


def compare(mini: pl.DataFrame, full: pl.DataFrame, cols=("tpot_p50_ms", "att_standard")) -> pl.DataFrame:
    """Mini replay next to the session's numbers, same variant and C."""
    keys = ["variant", "concurrency"]
    m = probe_table(mini).select(keys + list(cols)).rename({c: f"{c}_mini" for c in cols})
    f = probe_table(full).select(keys + list(cols)).rename({c: f"{c}_session" for c in cols})
    return m.join(f, on=keys, how="left").sort(keys)

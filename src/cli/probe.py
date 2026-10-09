"""Fixed-concurrency probe: compare engine variants cheaply before running full capacity searches.

    PYTHONPATH=src python -m cli.probe config/experiments/<probe>.yaml [--run-dir …]   (make probe EXP=…)

For each variant (engine_args merged over the preset; optional `_env` sets its environment, `_model` its
weights, e.g. `_model: qwen3-4b-fp8`, `_sampling` a dict merged over the experiment's `sampling`, e.g.
`{temperature: 0.7}`, and `_concurrency` a list replacing the probe levels, e.g. `[8]`) start the engine once,
then for each concurrency C keep exactly C requests in flight (users with zero think time) and record TTFT,
TPOT, the inter-token rhythm (p50 / p99 / max, share of stalls > 100 ms — prefill interruptions) and
throughput. Output: probe.parquet (one row per variant × C, written incrementally, resumable),
levels/<variant>_C=<c>.parquet (+ .answers.parquet, .canary.jsonl), one server log per variant, record files.
--deadline EPOCH (+ --variant-min M): a variant is not started when fewer than M minutes are left; it writes
no row, so a resume with more time measures it; the command then exits 3 (not "done").
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

import polars as pl

from cli.run import ROOT, _model, _prompts, _simulate, _slos, save_level
from measure.adapters.engine import Engine
from measure.adapters.record import write_run_files
from measure.domain.metrics import itl_summary, summarize
from shared.config import CONFIG_DIR, read_yaml
from workload.spec.domain.spec import ThinkTime, WorkloadSpec


def _save(rows: list[dict], path: Path) -> None:
    pl.from_dicts(rows, infer_schema_length=None).write_parquet(path)


def run_probe(
    exp_path: Path,
    argv: list[str],
    run_dir: Path | None = None,
    deadline: float | None = None,
    variant_min: float = 10.0,
) -> dict:
    exp = read_yaml(exp_path)
    model_path, model_entry = _model(exp)
    preset = (
        exp["engine"]
        if isinstance(exp["engine"], dict)
        else read_yaml(CONFIG_DIR / "engines" / f"{exp['engine']}.yaml")
    )
    spec = dataclasses.replace(
        WorkloadSpec.from_yaml(Path(exp["workload"]).read_text()), think=ThinkTime(fixed_s=0)
    )
    cfg = exp.get("probe", {})
    results = Path(exp.get("results_dir", ROOT / "results"))
    run_dir = run_dir or results / exp["name"] / time.strftime("%Y%m%d-%H%M%S")
    prompts = _prompts(exp, model_entry)
    python = os.environ.get("ENGINE_PYTHON", sys.executable)
    out_file = run_dir / "probe.parquet"
    write_run_files(
        run_dir,
        command=argv,
        engine_cmd=["(one per variant, see <variant>.server.log)"],
        config=exp,
        extra={
            "experiment": exp["name"],
            "gpu": os.environ.get("BENCH_GPU", "unknown"),
            "platform": os.environ.get("BENCH_PLATFORM", "unknown"),
            "plan": os.environ.get("BENCH_PLAN", "unknown"),
        },
        repo=ROOT,
        env=os.environ,
    )
    rows = pl.read_parquet(out_file).to_dicts() if out_file.exists() else []
    rows = [r for r in rows if r.get("status", "ok") == "ok"]  # failed levels are retried on resume
    done = {(r["variant"], r["concurrency"]) for r in rows}
    slos, _ = _slos(exp)
    measured_now = []
    search_like = {
        "warmup_s": cfg.get("warmup_s", 20),
        "measure_s": cfg.get("measure_s", 60),
        "start_spread_s": cfg.get("start_spread_s", 2.0),
        "min_requests": cfg.get("min_requests", 0),
        "max_measure_s": cfg.get("max_measure_s"),
    }
    skipped = []
    for variant, args in exp["variants"].items():
        args = dict(args or {})
        levels_c = args.pop("_concurrency", None) or cfg.get("concurrency", [1, 4, 8, 16])
        todo = [c for c in levels_c if (variant, c) not in done]
        if not todo:
            continue
        if deadline is not None and (deadline - time.time()) / 60 < variant_min:
            print(f"[probe] variant {variant} skipped: < {variant_min:g} min before the deadline", flush=True)
            skipped.append(variant)
            continue
        env = args.pop("_env", {})  # per-variant environment (e.g. SGLang overrides)
        # per-variant sampling (e.g. a temperature-0.7 check of a greedy probe), merged over the experiment's
        variant_exp = {**exp, "sampling": {**(exp.get("sampling") or {}), **args.pop("_sampling", {})}}
        # per-variant weights (e.g. _model: qwen3-4b-fp8): same tokenizer family, so the prompts are shared
        variant_model = _model({"model": args.pop("_model")})[0] if "_model" in args else model_path
        engine = Engine(
            preset,
            python=python,
            model_path=variant_model,
            port=0,
            log_path=run_dir / f"{variant}.server.log",
            overrides={**exp.get("engine_args", {}), **args},
            env=env,
        )
        pending = list(todo)
        try:
            with engine:
                engine.wait_ready(timeout_s=cfg.get("ready_timeout_s", 900))
                for c in todo:
                    window: dict = {}
                    records = asyncio.run(
                        _simulate(engine.base_url, c, spec, prompts, variant_exp, search_like, window)
                    )
                    s, itl = summarize(records, slos, window_s=window["window_s"]), itl_summary(records)
                    levels = run_dir / "levels"
                    levels.mkdir(exist_ok=True)
                    save_level(
                        records, levels / f"{variant}_C={c}.parquet", window, variant=variant, concurrency=c
                    )
                    ms = lambda d, k: round(getattr(d, k) * 1e3, 1) if d else None  # noqa: E731
                    rows.append(
                        {
                            "variant": variant,
                            "concurrency": c,
                            "status": "ok",
                            "error": None,
                            "n": s.n,
                            "n_failed": s.n_failed,
                            "ttft_p50_ms": ms(s.ttft, "p50"),
                            "ttft_p90_ms": ms(s.ttft, "p90"),
                            "tpot_p50_ms": ms(s.tpot, "p50"),
                            "tpot_p90_ms": ms(s.tpot, "p90"),
                            "itl_p50_ms": ms(itl, "p50"),
                            "itl_p99_ms": ms(itl, "p99"),
                            "itl_max_ms": ms(itl, "max"),
                            "stall_pct": round(itl.stall_share * 100, 2) if itl else None,
                            "total_tps": round(s.total_tps, 1),
                            "window_s": round(window["window_s"], 1),
                            **{f"att_{t}": round(v, 4) for t, v in s.attainment.items()},
                            "engine_cmd": " ".join(engine.command),
                        }
                    )
                    _save(rows, out_file)  # incremental: survives Studio restarts
                    measured_now.append((variant, c))
                    pending.remove(c)
        except Exception as e:  # one broken variant (OOM, bad flag) must not end the whole probe
            err = f"{type(e).__name__}: {e}".strip()[-400:]
            print(
                f"[probe] variant {variant} FAILED, continuing: {err.splitlines()[-1] if err else ''}",
                flush=True,
            )
            for c in pending:
                rows.append(
                    {
                        "variant": variant,
                        "concurrency": c,
                        "status": "failed",
                        "error": err,
                        "engine_cmd": " ".join(engine.command),
                    }
                )
            _save(rows, out_file)
    if not rows:
        raise SystemExit("probe: no level measured (every variant skipped?)")
    table = pl.from_dicts(rows, infer_schema_length=None).drop("engine_cmd").sort("variant", "concurrency")
    (run_dir / "probe.json").write_text(json.dumps(table.to_dicts(), indent=2))
    return {"run_dir": str(run_dir), "measured_now": measured_now, "table": table, "skipped": skipped}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", type=Path)
    ap.add_argument("--run-dir", type=Path, help="resume into an existing run directory")
    ap.add_argument("--deadline", type=float, help="epoch seconds: start no variant that would not fit")
    ap.add_argument("--variant-min", type=float, default=10.0, help="minutes one variant needs (default 10)")
    a = ap.parse_args()
    out = run_probe(
        a.experiment,
        argv=["python", "-m", "cli.probe", *sys.argv[1:]],
        run_dir=a.run_dir,
        deadline=a.deadline,
        variant_min=a.variant_min,
    )
    with pl.Config(tbl_rows=100, tbl_cols=20, tbl_width_chars=200):
        print(out["table"])
    print(out["run_dir"])
    if out["skipped"]:
        print(f"skipped for time (resume to measure): {out['skipped']}")
        sys.exit(3)


if __name__ == "__main__":
    main()

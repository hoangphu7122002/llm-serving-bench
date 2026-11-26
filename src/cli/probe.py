"""Fixed-concurrency probe: compare engine variants cheaply before running full capacity searches.

    PYTHONPATH=src python -m cli.probe configs/experiments/<probe>.yaml [--run-dir …]   (make probe EXP=…)

For each variant (engine_args merged over the preset; optional `_env` sets its environment, `_model` its
weights, e.g. `_model: qwen3-4b-fp8`, `_sampling` a dict merged over the experiment's `sampling`, e.g.
`{temperature: 0.7}`, and `_concurrency` a list replacing the probe levels, e.g. `[8]`) start the engine once,
then for each concurrency C keep exactly C requests in flight (users with zero think time) and record TTFT,
TPOT, the inter-token rhythm (p50 / p99 / max, share of stalls > 100 ms — prefill interruptions) and
throughput. Output: probe.parquet (one row per variant × C, written incrementally, resumable),
levels/<variant>_C=<c>.parquet (+ .answers.parquet, .canary.jsonl), one server log per variant, record files.
--deadline EPOCH (+ --variant-min M): a variant is not started when fewer than M minutes are left; it writes
no row, so a resume with more time measures it; the command then exits 3 (not "done").

--embedding (PROBE_MODE embedding, note 29): the experiment model is an EMBEDDING model served ALONE; for each
variant and each request mode of `embed.requests` (default single = 1 x 512 tokens, the RAG query; batch =
32 x 512, indexing) a closed-loop ladder of C clients on /v1/embeddings (`probe.concurrency`, default
1 … 256; a mode's own `concurrency` replaces it). Per level: n, failures, calls / inputs / tokens per second,
latency p50 / p95 / p99 / max. Output: embed.parquet (incremental, resumable), probe.json (the table),
embed-capacity.json (per variant x mode: the most calls/s with p95 <= embed.limit_p95_ms (100) and 0 failures,
and the most tokens/s of any level), levels/<variant>_<mode>_C=<c>.parquet (every call). --deadline: a level
that would end after it is not started (exit 3).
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

from cli.run import ROOT, _model, _prompts, _simulate, _slos, _text_prompts, save_level
from measure.adapters.engine import Engine
from measure.adapters.record import write_run_files
from measure.adapters.sidecar import embed_closed_loop, embed_texts
from measure.domain.embed import EMBED_P95_LIMIT_MS, embed_capacity, ladder_stats, request_modes
from measure.domain.metrics import itl_summary, summarize
from shared.config import CONFIG_DIR, load_experiment, read_yaml
from workload.spec.domain.spec import ThinkTime, WorkloadSpec

EMBED_LADDER = [1, 2, 4, 8, 16, 32, 64, 128, 256]  # clients of the embedding probe (closed loop)
EMBED_TEXTS = (
    128  # distinct input texts per length; the engines run without prefix cache: repeats are not hits
)


def _save(rows: list[dict], path: Path) -> None:
    pl.from_dicts(rows, infer_schema_length=None).write_parquet(path)


def run_probe(
    exp_path: Path,
    argv: list[str],
    run_dir: Path | None = None,
    deadline: float | None = None,
    variant_min: float = 10.0,
) -> dict:
    exp = load_experiment(exp_path)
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


def run_embed_probe(
    exp_path: Path, argv: list[str], run_dir: Path | None = None, deadline: float | None = None
) -> dict:
    """The embedding capacity ladder (--embedding, see the module docstring)."""
    exp = load_experiment(exp_path)
    model_path, model_entry = _model(exp)
    preset = (
        exp["engine"]
        if isinstance(exp["engine"], dict)
        else read_yaml(CONFIG_DIR / "engines" / f"{exp['engine']}.yaml")
    )
    cfg, emb = exp.get("probe", {}), exp.get("embed") or {}
    modes, limit = request_modes(emb.get("requests")), emb.get("limit_p95_ms", EMBED_P95_LIMIT_MS)
    results = Path(exp.get("results_dir", ROOT / "results"))
    run_dir = run_dir or results / exp["name"] / time.strftime("%Y%m%d-%H%M%S")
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
    # exact-length texts by the EMBEDDING model tokenizer (rag class = corpus documents, as the sidecar)
    prompts = _text_prompts(exp, model_entry)
    texts = {n: embed_texts(prompts, n, n=EMBED_TEXTS) for n in {m["tokens"] for m in modes.values()}}
    out_file = run_dir / "embed.parquet"
    rows = pl.read_parquet(out_file).to_dicts() if out_file.exists() else []
    rows = [r for r in rows if r.get("status", "ok") == "ok"]  # failed levels are retried on resume
    done = {(r["variant"], r["request"], r["concurrency"]) for r in rows}
    warmup_s, measure_s = cfg.get("warmup_s", 10), cfg.get("measure_s", 45)
    level_s = warmup_s + (cfg.get("max_measure_s") or measure_s) + 15  # + the calls in flight at the end
    measured_now, skipped = [], []
    levels = run_dir / "levels"
    levels.mkdir(parents=True, exist_ok=True)
    for variant, args in exp["variants"].items():
        args = dict(args or {})
        env = args.pop("_env", {})
        todo = [
            (q, c)
            for q, m in modes.items()
            for c in (m["concurrency"] or cfg.get("concurrency") or EMBED_LADDER)
            if (variant, q, c) not in done
        ]
        if not todo:
            continue
        engine = Engine(
            preset,
            python=os.environ.get("ENGINE_PYTHON", sys.executable),
            model_path=model_path,
            port=0,
            log_path=run_dir / f"{variant}.server.log",
            overrides={**exp.get("engine_args", {}), **args},
            env=env,
        )
        pending = list(todo)
        try:
            with engine:
                engine.wait_ready(timeout_s=cfg.get("ready_timeout_s", 900))
                for q, c in todo:
                    if deadline is not None and time.time() + level_s > deadline:
                        print(
                            f"[probe] {variant} {q} C={c}: skipped, would end after the deadline", flush=True
                        )
                        skipped += [f"{variant}/{qq}/C={cc}" for qq, cc in pending]
                        pending = []  # no row: a resume with more time measures them
                        break
                    m = modes[q]
                    calls, window = asyncio.run(
                        embed_closed_loop(
                            engine.base_url,
                            c,
                            texts[m["tokens"]],
                            m["inputs"],
                            warmup_s,
                            measure_s,
                            min_requests=cfg.get("min_requests", 0),
                            max_measure_s=cfg.get("max_measure_s"),
                            start_spread_s=cfg.get("start_spread_s", 0.5),
                            timeout_s=emb.get("timeout_s", 120.0),
                        )
                    )
                    pl.from_dicts(calls).write_parquet(levels / f"{variant}_{q}_C={c}.parquet")
                    bounds = (window["window_start"], window["window_end"])
                    rows.append(
                        {
                            "variant": variant,
                            "request": q,
                            "inputs": m["inputs"],
                            "tokens": m["tokens"],
                            "concurrency": c,
                            "status": "ok",
                            "error": None,
                            **ladder_stats(calls, *bounds, m["inputs"], m["tokens"]),
                            "engine_cmd": " ".join(engine.command),
                        }
                    )
                    _save(rows, out_file)  # incremental: survives restarts
                    measured_now.append((variant, q, c))
                    pending.remove((q, c))
        except Exception as e:  # a variant that cannot start (OOM, bad flag) is a result; the others go on
            err = f"{type(e).__name__}: {e}".strip()[-400:]
            print(
                f"[probe] variant {variant} FAILED, continuing: {err.splitlines()[-1] if err else ''}",
                flush=True,
            )
            for q, c in pending:
                rows.append(
                    {
                        "variant": variant,
                        "request": q,
                        "inputs": modes[q]["inputs"],
                        "tokens": modes[q]["tokens"],
                        "concurrency": c,
                        "status": "failed",
                        "error": err,
                        "engine_cmd": " ".join(engine.command),
                    }
                )
            _save(rows, out_file)
    if not rows:
        raise SystemExit("probe --embedding: no level measured (every level skipped?)")
    table = (
        pl.from_dicts(rows, infer_schema_length=None)
        .drop("engine_cmd")
        .sort("variant", "request", "concurrency")
    )
    (run_dir / "probe.json").write_text(json.dumps(table.to_dicts(), indent=2))
    capacity = embed_capacity([r for r in table.to_dicts() if r["status"] == "ok"], limit)
    (run_dir / "embed-capacity.json").write_text(json.dumps(capacity, indent=2))
    return {
        "run_dir": str(run_dir),
        "measured_now": measured_now,
        "table": table,
        "capacity": capacity,
        "skipped": skipped,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", type=Path)
    ap.add_argument("--run-dir", type=Path, help="resume into an existing run directory")
    ap.add_argument("--deadline", type=float, help="epoch seconds: start no variant that would not fit")
    ap.add_argument("--variant-min", type=float, default=10.0, help="minutes one variant needs (default 10)")
    ap.add_argument(
        "--embedding", action="store_true", help="embedding capacity ladder (PROBE_MODE embedding)"
    )
    a = ap.parse_args()
    if a.embedding:
        out = run_embed_probe(
            a.experiment, ["python", "-m", "cli.probe", *sys.argv[1:]], run_dir=a.run_dir, deadline=a.deadline
        )
        with pl.Config(tbl_rows=100, tbl_cols=20, tbl_width_chars=200):
            print(out["table"])
        print(json.dumps(out["capacity"], indent=1))
        print(out["run_dir"])
        if out["skipped"]:
            print(f"skipped for time (resume to measure): {out['skipped']}")
            sys.exit(3)
        return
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

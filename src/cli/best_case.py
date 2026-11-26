"""make best-case — best-case throughput of one engine on one GPU (plan best-case-l4, docs/notes/21): ALL
short prompts, fixed output length, NO think time. C clients in a closed loop (each sends its next request the
moment
the last one ended), swept over C = 1, 4, 16, 32, 64, 128.

    PYTHONPATH=src python -m cli.best_case --experiment <run>/configs/capacity-best.yaml \\
        --spec "$BEST_CASE" --out <session>/best-case [--engine-name vllm] [--no-engine-preset] [--quick]

--spec = the plan param BEST_CASE (JSON): {concurrency, prompt_tokens [lo, hi], max_tokens, warmup_s,
measure_s,
engines: [{name, engine (a configs/engines preset), engine_args}]}. An engine entry is all a new engine needs
(e.g. a TensorRT-LLM preset later): this mode only talks the OpenAI streaming API.
--engine-name: run only that entry (default: every entry, one engine start each, one after the other).
--no-engine-preset: keep the experiment's own engine (dry run: the fake engine stands in for every entry).
--quick: seconds-long levels, C <= 4 (dry run). The deadline is SESSION_DEADLINE - --margin-s: a level that no
longer fits is not started (its engine entry ends, the report shows what was measured).
Outputs per engine: <out>/<name>/{levels/C=<n>.{json,parquet}, server.log, command.txt, metadata.json, …};
<out>/{best-case.json, report.md} (all engines, from the files on disk).
Resumable: finished levels are reused.
Exit 2 = bad --spec. A failed engine start never stops the other entries (exit 1 at the end).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

import httpx
import polars as pl

from cli.run import ROOT, _adapter_sender, _model, _prompts
from measure.adapters.best_case import closed_loop
from measure.adapters.engine import Engine
from measure.adapters.record import write_run_files
from measure.domain.best_case import BestCaseSpec, level_stats, parse_spec, report_md
from shared.config import CONFIG_DIR, load_experiment, read_yaml

START_S = 600  # an engine's cold start the deadline check keeps room for (vLLM ~7 min)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--experiment", type=Path, required=True, help="the validated config (model, sampling, prompts)"
    )
    ap.add_argument("--spec", required=True, help="JSON: the plan param BEST_CASE")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--engine-name", help="run only this entry of the spec's engines")
    ap.add_argument("--no-engine-preset", action="store_true", help="keep the experiment's engine (dry run)")
    ap.add_argument("--quick", action="store_true", help="seconds-long levels, C <= 4 (dry run)")
    ap.add_argument(
        "--margin-s", type=float, default=300, help="start no level this long before the deadline"
    )
    return ap.parse_args(argv)


def level_files(out: Path, name: str, c: int) -> tuple[Path, Path]:
    d = out / name / "levels"
    return d / f"C={c}.json", d / f"C={c}.parquet"


def save_level(records, stats: dict, json_path: Path, parquet_path: Path) -> None:
    rows = [
        {k: v for k, v in r.__dict__.items() if k != "answer"} | {"token_times": list(r.token_times)}
        for r in records
    ]
    pl.DataFrame(rows).write_parquet(parquet_path)
    json_path.write_text(json.dumps(stats))  # last: its existence = the level is complete


def collect(out: Path, spec: BestCaseSpec) -> dict[str, list[dict]]:
    """Level rows on disk, per engine entry, ascending C (entries with no level yet are left out)."""
    results = {}
    for e in spec.engines:
        rows = [json.loads(p.read_text()) for p in (out / e["name"] / "levels").glob("C=*.json")]
        if rows:
            results[e["name"]] = sorted(rows, key=lambda r: r["concurrency"])
    return results


def write_report(out: Path, spec: BestCaseSpec) -> None:
    results = collect(out, spec)
    (out / "best-case.json").write_text(
        json.dumps({"spec": spec.__dict__, "results": results}, indent=2) + "\n"
    )
    (out / "report.md").write_text(report_md(spec, results))


async def _level(base_url: str, exp: dict, prompts, spec: BestCaseSpec, c: int, seed: int):
    limits = httpx.Limits(max_connections=c + 8, max_keepalive_connections=c + 8)
    async with httpx.AsyncClient(base_url=base_url, limits=limits, timeout=None) as http:
        return await closed_loop(_adapter_sender(http, exp), prompts, spec, c, seed)


def run_engine(
    entry: dict,
    exp: dict,
    spec: BestCaseSpec,
    out: Path,
    use_preset: bool,
    deadline,
    margin_s: float,
    argv: list[str],
) -> None:
    name = entry["name"]
    todo = [c for c in spec.levels if not level_files(out, name, c)[0].exists()]
    if not todo:
        print(f"best-case {name}: all levels on disk", flush=True)
        return
    level_s = spec.warmup_s + spec.measure_s + 60  # + in-flight tail and file writes
    if deadline and time.time() + (START_S if use_preset else 5) + level_s > deadline - margin_s:
        print(f"best-case {name}: skipped, no time before the deadline", flush=True)
        return
    run_dir = out / name
    (run_dir / "levels").mkdir(parents=True, exist_ok=True)
    model_path, model_entry = _model(exp)
    if use_preset:
        preset = read_yaml(CONFIG_DIR / "engines" / f"{entry['engine']}.yaml")
        # the experiment's own flags (the validated winner's: FP8 KV, backends) only for the same preset,
        # as in validate
        base = (exp.get("engine_args") or {}) if entry["engine"] == exp.get("engine") else {}
        flags = {**base, **entry["engine_args"]}
    else:
        preset = (
            exp["engine"]
            if isinstance(exp["engine"], dict)
            else read_yaml(CONFIG_DIR / "engines" / f"{exp['engine']}.yaml")
        )
        flags = exp.get("engine_args")
    engine = Engine(
        preset,
        python=os.environ.get("ENGINE_PYTHON", sys.executable),
        model_path=model_path,
        port=0,
        log_path=run_dir / "server.log",
        overrides=flags,
    )
    write_run_files(
        run_dir,
        command=argv,
        engine_cmd=engine.command,
        config={**exp, "best_case": entry},
        extra={
            "experiment": f"best-case-{name}",
            "gpu": os.environ.get("BENCH_GPU", "unknown"),
            "platform": os.environ.get("BENCH_PLATFORM", "unknown"),
            "plan": os.environ.get("BENCH_PLAN", "unknown"),
        },
        repo=ROOT,
        env=os.environ,
    )
    prompts = _prompts(exp, model_entry)
    with engine:
        engine.wait_ready(timeout_s=900)
        for c in todo:
            if deadline and time.time() + level_s > deadline - margin_s:
                print(f"best-case {name}: stopped before C={c} (deadline)", flush=True)
                break
            records, start, end = asyncio.run(
                _level(engine.base_url, exp, prompts, spec, c, exp.get("seed", 0) + c)
            )
            stats = level_stats(records, c, start, end, spec.max_tokens)
            jp, pp = level_files(out, name, c)
            save_level(records, stats, jp, pp)
            print(
                f"best-case {name} C={c}: {stats['agg_tps']:.1f} tok/s, {stats['ok']} ok, "
                f"{stats['failed']} failed",
                flush=True,
            )


def main(argv: list[str] | None = None) -> None:
    a = parse_args(argv)
    try:
        spec = parse_spec(json.loads(a.spec), quick=a.quick)
        entries = [spec.engine(a.engine_name)] if a.engine_name else list(spec.engines)
    except (ValueError, KeyError, TypeError) as e:
        print(f"best-case: bad --spec: {e}", file=sys.stderr)
        sys.exit(2)
    exp = load_experiment(a.experiment)
    deadline = float(os.environ["SESSION_DEADLINE"]) if os.environ.get("SESSION_DEADLINE") else None
    a.out.mkdir(parents=True, exist_ok=True)
    failed = 0
    for entry in entries:
        try:
            run_engine(
                entry,
                exp,
                spec,
                a.out,
                not a.no_engine_preset,
                deadline,
                a.margin_s,
                ["python", "-m", "cli.best_case", *(argv if argv is not None else sys.argv[1:])],
            )
        except Exception as e:  # one engine failing to start must not cost the others
            failed += 1
            print(f"best-case {entry['name']}: FAILED: {e!r}", file=sys.stderr, flush=True)
        write_report(a.out, spec)
    print((a.out / "report.md").read_text())
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()

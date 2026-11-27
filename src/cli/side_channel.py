"""make side-channel — the prefix-cache timing side channel on one GPU (plan l40s-box-side-channel, 43a): does
a cache hit show in TTFT, at which shared-prefix length, under how much background load, and does vLLM's
per-user cache_salt close it? Method and classifier: measure/side_channel.py.

    PYTHONPATH=src python -m cli.side_channel --experiment <run>/configs/capacity-best.yaml \\
        --spec "$SIDE_CHANNEL" --out <session>/side-channel [--engine-name vllm] [--no-engine-preset] \\
        [--quick]

--spec = the plan param SIDE_CHANNEL (JSON): {prefix_tokens, suffix_tokens, secret_tokens, trials, loads,
warmup_s, probe_s, load_workers, engines: [{name, engine (configs/engines preset), engine_args, defences}]}.
--experiment gives the model, the load's workload + prompts, and (for an entry of the SAME engine preset)
its flags, as cli.best_case. --no-engine-preset: the experiment's own engine (dry run: the fake engine).
--quick: seconds-long levels, U <= 4 (dry run). No level starts after SESSION_DEADLINE - --margin-s.
ETHICS: only our own local engine (started and stopped here) with synthetic token ids.
Outputs per engine: <out>/<name>/{levels/U=<u>.{parquet,json}, salt_check.json, server.log, command.txt,
metadata.json}; <out>/{report.md, side-channel.json, side-channel.csv} (all engines, from the files on disk).
Resumable: finished levels are reused. Exit 2 = bad --spec; a failed engine never stops the others (exit 1).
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

from cli.run import ROOT, _model, _prompts
from measure.engine import Engine
from measure.record import write_run_files
from measure.side_channel import SideChannelSpec, make_trials, parse_spec, report_md, summarize
from measure.side_channel_io import http_sender, probe_level, salt_check
from shared.config import CONFIG_DIR, load_experiment, read_yaml
from workload.spec.spec import WorkloadSpec

START_S = 600  # an engine's cold start the deadline check keeps room for (vLLM ~7 min)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", type=Path, required=True, help="the validated config (model, workload)")
    ap.add_argument("--spec", required=True, help="JSON: the plan param SIDE_CHANNEL")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--engine-name", help="run only this entry of the spec's engines")
    ap.add_argument("--no-engine-preset", action="store_true", help="keep the experiment's engine (dry run)")
    ap.add_argument("--quick", action="store_true", help="seconds-long levels, U <= 4 (dry run)")
    ap.add_argument(
        "--margin-s", type=float, default=300, help="start no level this long before the deadline"
    )
    return ap.parse_args(argv)


def level_files(out: Path, name: str, users: int) -> tuple[Path, Path]:
    d = out / name / "levels"
    return d / f"U={users}.json", d / f"U={users}.parquet"


def collect(out: Path, spec: SideChannelSpec) -> tuple[list[dict], dict[str, dict]]:
    """Every probe row on disk (all engines) and each engine's salt self-check."""
    rows, checks = [], {}
    for e in spec.engines:
        d = out / e["name"]
        for p in sorted((d / "levels").glob("U=*.parquet")):
            rows += pl.read_parquet(p).to_dicts()
        if (d / "salt_check.json").exists():
            checks[e["name"]] = json.loads((d / "salt_check.json").read_text())
    return rows, checks


def write_report(out: Path, spec: SideChannelSpec) -> None:
    rows, checks = collect(out, spec)
    summary = summarize(rows)
    (out / "side-channel.json").write_text(
        json.dumps({"spec": spec.__dict__, "salt_checks": checks, "summary": summary}, indent=2) + "\n"
    )
    if summary:
        pl.DataFrame(summary).write_csv(out / "side-channel.csv")
    (out / "report.md").write_text(report_md(spec, summary, checks))


def _load_job(exp: dict, base_url: str, users: int, spec: SideChannelSpec, prompts, seed: int) -> dict | None:
    """The background load of one level: run_workers' job (U users of the experiment's workload)."""
    if users == 0:
        return None
    return {
        "base_url": base_url,
        "n_users": users,
        "spec": WorkloadSpec.from_yaml(Path(exp["workload"]).read_text()),
        "prompts": prompts,
        "exp": {k: exp[k] for k in ("served_model", "sampling") if k in exp},
        "users_kwargs": {
            "warmup_s": spec.warmup_s,
            "measure_s": spec.probe_s,
            "seed": seed,
            "stationary": True,  # users start mid-think, as in steady state (validate's levels)
        },
    }


def _engine(entry: dict, exp: dict, run_dir: Path, use_preset: bool) -> Engine:
    model_path, _ = _model(exp)
    if use_preset:
        preset = read_yaml(CONFIG_DIR / "engines" / f"{entry['engine']}.yaml")
        # the experiment's own flags (FP8 KV, backends) only for the same preset, as cli.best_case
        base = (exp.get("engine_args") or {}) if entry["engine"] == exp.get("engine") else {}
        flags = {**base, **entry["engine_args"]}
    else:
        preset = (
            exp["engine"]
            if isinstance(exp["engine"], dict)
            else read_yaml(CONFIG_DIR / "engines" / f"{exp['engine']}.yaml")
        )
        flags = exp.get("engine_args")
    return Engine(
        preset,
        python=os.environ.get("ENGINE_PYTHON", sys.executable),
        model_path=model_path,
        port=0,
        log_path=run_dir / "server.log",
        overrides=flags,
    )


def run_engine(
    entry: dict,
    exp: dict,
    spec: SideChannelSpec,
    out: Path,
    use_preset: bool,
    deadline,
    margin_s: float,
    argv: list[str],
) -> None:
    name = entry["name"]
    todo = [u for u in spec.loads if not level_files(out, name, u)[0].exists()]
    if not todo:
        print(f"side-channel {name}: all levels on disk", flush=True)
        return
    level_s = spec.warmup_s + spec.probe_s + 60  # + load start / drain and file writes
    if deadline and time.time() + (START_S if use_preset else 5) + level_s > deadline - margin_s:
        print(f"side-channel {name}: skipped, no time before the deadline", flush=True)
        return
    run_dir = out / name
    (run_dir / "levels").mkdir(parents=True, exist_ok=True)
    engine = _engine(entry, exp, run_dir, use_preset)
    write_run_files(
        run_dir,
        command=argv,
        engine_cmd=engine.command,
        config={**exp, "side_channel": entry},
        extra={
            "experiment": f"side-channel-{name}",
            "gpu": os.environ.get("BENCH_GPU", "unknown"),
            "platform": os.environ.get("BENCH_PLATFORM", "unknown"),
            "plan": os.environ.get("BENCH_PLAN", "unknown"),
        },
        repo=ROOT,
        env=os.environ,
    )
    _, model_entry = _model(exp)
    prompts = _prompts(exp, model_entry)
    model = exp.get("served_model", "default")
    with engine:
        engine.wait_ready(timeout_s=900)

        async def check():
            async with httpx.AsyncClient(base_url=engine.base_url, timeout=None) as http:
                return await salt_check(http_sender(http), model, seed=spec.seed)

        chk = asyncio.run(check())  # also proves the cache report works (cached_same > 0)
        (run_dir / "salt_check.json").write_text(json.dumps(chk) + "\n")
        print(f"side-channel {name}: cache_salt {chk['verdict']} {chk}", flush=True)
        for i, users in enumerate(spec.loads):
            if users not in todo:
                continue
            if deadline and time.time() + level_s > deadline - margin_s:
                print(f"side-channel {name}: stopped before U={users} (deadline)", flush=True)
                break
            seed = spec.seed * 1_000 + i  # fresh secrets per level: an earlier level's cache can't hit
            trials = make_trials(spec, entry["defences"], seed)
            job = _load_job(exp, engine.base_url, users, spec, prompts, seed)
            rows, load = asyncio.run(
                probe_level(
                    engine.base_url, trials, model, job, spec.load_workers, spec.warmup_s, spec.probe_s
                )
            )
            jp, pp = level_files(out, name, users)
            tagged = [{"engine": name, "users": users, **r} for r in rows]
            pl.DataFrame(tagged, schema_overrides={"ttft_s": pl.Float64}).write_parquet(pp)
            jp.write_text(
                json.dumps({"users": users, "probes": len(rows), "trials": len(trials), "load": load})
            )
            print(f"side-channel {name} U={users}: {len(rows)}/{len(trials)} probes, load {load}", flush=True)


def main(argv: list[str] | None = None) -> None:
    a = parse_args(argv)
    try:
        spec = parse_spec(json.loads(a.spec), quick=a.quick)
        entries = [spec.engine(a.engine_name)] if a.engine_name else list(spec.engines)
    except (ValueError, KeyError, TypeError) as e:
        print(f"side-channel: bad --spec: {e}", file=sys.stderr)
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
                ["python", "-m", "cli.side_channel", *(argv if argv is not None else sys.argv[1:])],
            )
        except Exception as e:  # one engine failing to start must not cost the others
            failed += 1
            print(f"side-channel {entry['name']}: FAILED: {e!r}", file=sys.stderr, flush=True)
        write_report(a.out, spec)
    print((a.out / "report.md").read_text())
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()

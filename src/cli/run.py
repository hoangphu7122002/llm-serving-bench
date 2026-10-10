"""Run one capacity experiment from a YAML file and record everything needed to reproduce it.

    PYTHONPATH=src python -m cli.run config/experiments/<name>.yaml [--run-dir results/<exp>/<run_id>]

Steps: write command / config / metadata / env → start the engine → capacity search (each load level U:
simulate U users, summarize, save levels/U=<n>.parquet) → summary.parquet + one row in results/runs.csv.
Re-running with --run-dir reuses every level already on disk (Studio restarts, interrupted runs).
Experiment keys: name, model | model_path, engine (preset name or inline), engine_args, workload,
prompts (corpus | words), slo_tiers | config/slo.yaml, pass_ratio, sampling, search, seed, results_dir.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import sys
import time
from pathlib import Path

import httpx
import polars as pl

from measure.adapters.client import stream_chat
from measure.adapters.engine import Engine
from measure.adapters.gpu import GpuSampler
from measure.adapters.record import append_run_index, write_run_files
from measure.domain.metrics import prefix_hit_share, summarize
from measure.domain.search import CapacitySearch
from measure.domain.users import in_measure_window, run_users
from shared.config import CONFIG_DIR, load_slos, read_yaml
from shared.types import SLO
from workload.spec.domain.spec import WorkloadSpec

ROOT = Path(__file__).resolve().parents[2]


class WordPrompts:
    """Placeholder text of the right length (tests / smoke runs without a tokenizer)."""

    def message(self, kind, n_tok, rng):
        return " ".join([kind] * n_tok)


def _prompts(exp: dict, model_entry: dict | None):
    if exp.get("prompts", "corpus") == "words":
        return WordPrompts()
    from workload.corpus.adapters import load_corpus
    from workload.spec.adapters import load_tokenizer
    from workload.spec.domain.prompts import PromptBuilder

    tokenizer = load_tokenizer(model_entry.get("config_from", model_entry["hf_id"]))
    return PromptBuilder(tokenizer, load_corpus(part="load"))


def save_level(records, path: Path, window: dict, **cols) -> None:
    """Timings → `path`; answers → `<stem>.answers.parquet` (zstd); canary → `<stem>.canary.jsonl`.

    The timings hold only the requests sent in the measurement window. The answers are kept apart (so the
    timing files stay small) and hold EVERY request of the level, warm-up included, with an `in_window`
    column: more prompts shared across configs → more pairs for the paired quality metrics."""
    timing = [
        {k: v for k, v in r.__dict__.items() if k != "answer"} | {"token_times": list(r.token_times)}
        for r in records
    ]
    lit = [pl.lit(v).alias(k) for k, v in cols.items()]
    pl.DataFrame(timing).with_columns(lit).write_parquet(path)
    keep = ("user", "klass", "turn", "prompt_sha", "adapter", "out_tok", "status", "answer")
    if "all_records" in window:
        bounds = (window["window_start"], window["window_end"])
        answers = [(r, in_measure_window(r, *bounds)) for r in window["all_records"]]
    else:  # callers that only have the window's records
        answers = [(r, True) for r in records]
    pl.DataFrame(
        [{k: getattr(r, k) for k in keep} | {"in_window": w} for r, w in answers],
        schema_overrides={"answer": pl.Utf8, "in_window": pl.Boolean},
    ).with_columns(lit).write_parquet(path.with_name(f"{path.stem}.answers.parquet"), compression="zstd")
    if window.get("canary"):
        lines = "".join(json.dumps(c) + "\n" for c in window["canary"])
        path.with_name(f"{path.stem}.canary.jsonl").write_text(lines)


def _model(exp: dict) -> tuple[str, dict | None]:
    if "model_path" in exp:
        return exp["model_path"], None
    entry = read_yaml(CONFIG_DIR / "models.yaml")[exp["model"]]
    model_dir = Path(os.environ.get("MODEL_DIR", Path.home() / "models"))
    return str(model_dir / entry["hf_id"].split("/")[1].lower()), entry


def _slos(exp: dict) -> tuple[list[SLO], float]:
    if "slo_tiers" in exp:
        return [SLO(n, t["ttft_s"], t["tpot_s"]) for n, t in exp["slo_tiers"].items()], exp["pass_ratio"]
    slos, ratio = load_slos()
    return slos, exp.get("pass_ratio", ratio)


def run_experiment(exp_path: Path, argv: list[str], run_dir: Path | None = None) -> dict:
    exp = read_yaml(exp_path)
    model_path, model_entry = _model(exp)
    preset = (
        exp["engine"]
        if isinstance(exp["engine"], dict)
        else read_yaml(CONFIG_DIR / "engines" / f"{exp['engine']}.yaml")
    )
    spec = WorkloadSpec.from_yaml(Path(exp["workload"]).read_text())
    slos, pass_ratio = _slos(exp)
    search_cfg = exp.get("search", {})
    # BENCH_RESULTS_DIR: dry runs / tests keep runs.csv and default run dirs out of the repo's results/
    results = Path(exp.get("results_dir") or os.environ.get("BENCH_RESULTS_DIR") or ROOT / "results")
    run_dir = run_dir or results / exp["name"] / time.strftime("%Y%m%d-%H%M%S")
    prompts = _prompts(exp, model_entry)
    python = os.environ.get("ENGINE_PYTHON", sys.executable)

    engine = Engine(
        preset,
        python=python,
        model_path=model_path,
        port=0,
        log_path=run_dir / "server.log",
        overrides=exp.get("engine_args"),
    )
    meta = write_run_files(
        run_dir,
        command=argv,
        engine_cmd=engine.command,
        config=exp,
        extra={
            "experiment": exp["name"],
            "gpu": os.environ.get("BENCH_GPU", "unknown"),
            "platform": os.environ.get("BENCH_PLATFORM", "unknown"),
            "plan": os.environ.get("BENCH_PLAN", "unknown"),
            "data_version": os.environ.get("BENCH_DATA_VERSION", "unknown"),
        },
        repo=ROOT,
        env=os.environ,
    )
    levels_dir = run_dir / "levels"
    levels_dir.mkdir(exist_ok=True)
    measured_now: list[int] = []
    status = "fail"

    def measure(users: int) -> dict[str, float]:
        path = levels_dir / f"U={users}.parquet"
        if not path.exists():
            with GpuSampler(interval_s=search_cfg.get("gpu_interval_s", 0.5)) as gpu:
                window: dict = {}
                records = asyncio.run(
                    _simulate(engine.base_url, users, spec, prompts, exp, search_cfg, window)
                )
            if gpu.rows:
                pl.DataFrame(gpu.rows).with_columns(pl.lit(users).alias("users")).write_parquet(
                    levels_dir / f"gpu_U={users}.parquet"
                )
            s = summarize(records, slos, window_s=window["window_s"])
            save_level(records, path, window, users=users)
            (levels_dir / f"U={users}.json").write_text(
                json.dumps(
                    {
                        "users": users,
                        "attainment": s.attainment,
                        "n": s.n,
                        "n_failed": s.n_failed,
                        "total_tps": s.total_tps,
                        "window_s": window["window_s"],
                        "prefix_hit": prefix_hit_share(records),
                        "gpu": gpu.unavailable or "sampled",
                    }
                )
            )
            measured_now.append(users)
        return json.loads((levels_dir / f"U={users}.json").read_text())["attainment"]

    users: dict[str, int] = {}
    try:
        with engine:
            engine.wait_ready(timeout_s=search_cfg.get("ready_timeout_s", 900))
            if search_cfg.get("fixed"):  # given levels only (validation): no search below a failing U
                levels = sorted(search_cfg.get("levels") or [search_cfg["start"]])
                atts = {u: measure(u) for u in levels}  # one engine start for every level
                users = {
                    slo.name: max((u for u, a in atts.items() if a[slo.name] >= pass_ratio), default=0)
                    for slo in slos
                }
            else:
                search = CapacitySearch(
                    measure,
                    pass_ratio,
                    start=search_cfg.get("start", 8),
                    max_users=search_cfg.get("max_users", 1024),
                    rel_tol=search_cfg.get("rel_tol", 0.05),
                )
                users = {slo.name: search.max_users(slo.name) for slo in slos}
        status = "ok"
    finally:
        rows = [json.loads(p.read_text()) for p in sorted(levels_dir.glob("U=*.json"))]
        if rows:
            pl.DataFrame(
                [
                    {
                        "users": r["users"],
                        "n": r["n"],
                        "n_failed": r["n_failed"],
                        "total_tps": r["total_tps"],
                        **{f"attainment_{k}": v for k, v in r["attainment"].items()},
                    }
                    for r in rows
                ]
            ).sort("users").write_parquet(run_dir / "summary.parquet")
        meta |= {"status": status, "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "users": users}
        (run_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        append_run_index(
            results / "runs.csv",
            {
                "run_id": run_dir.name,
                "experiment": exp["name"],
                "date": meta["started_at"],
                "platform": meta["platform"],
                "gpu": meta["gpu"],
                "model": exp.get("model", model_path),
                "command": " ".join(argv),
                "status": status,
                **{f"users_{s.name}": users.get(s.name, "") for s in slos},
            },
        )
    return {"run_dir": str(run_dir), "users": users, "measured_now": measured_now}


CANARY_PROMPT = (
    "Explain in three short sentences why the sky is blue, then give one everyday example of the same effect."
)


async def _canary(http: httpx.AsyncClient, exp: dict, every_s: float, out: list[dict]) -> None:
    """A fixed greedy prompt every `every_s` while the load runs. Its answer must never change: a different
    answer under load (batching, prefix cache, HiCache) means the engine returned wrong numbers."""
    cfg = exp.get("canary", {})
    messages = [{"role": "user", "content": cfg.get("prompt", CANARY_PROMPT)}]
    while True:
        record, answer = await stream_chat(
            http,
            model=exp.get("served_model", "default"),
            messages=messages,
            max_tokens=cfg.get("max_tokens", 48),
            sampling={"temperature": 0},
            exact_length=False,
        )
        ttft = record.token_times[0] - record.t_send if record.token_times else None
        out.append({"t_send": record.t_send, "status": record.status, "ttft_s": ttft, "answer": answer})
        await asyncio.sleep(every_s)


async def _simulate(
    base_url: str, users: int, spec: WorkloadSpec, prompts, exp: dict, cfg: dict, stats: dict
):
    limits = httpx.Limits(max_connections=users + 8, max_keepalive_connections=users + 8)
    async with httpx.AsyncClient(base_url=base_url, limits=limits, timeout=None) as http:

        async def send(messages, max_tokens, adapter):
            sampling = exp.get("sampling")
            if adapter is not None:
                sampling = {**(sampling or {}), "lora_path": adapter}
            return await stream_chat(
                http,
                model=exp.get("served_model", "default"),
                messages=messages,
                max_tokens=max_tokens,
                sampling=sampling,
            )

        every_s = exp.get("canary", {}).get("every_s", 0)
        canary = (
            asyncio.create_task(_canary(http, exp, every_s, stats.setdefault("canary", [])))
            if every_s
            else None
        )
        try:
            return await run_users(
                users,
                spec,
                prompts,
                send,
                warmup_s=cfg.get("warmup_s", 30),
                measure_s=cfg.get("measure_s", 120),
                seed=exp.get("seed", 0),
                start_spread_s=cfg.get("start_spread_s"),  # default: the spec's mean think time
                min_requests=cfg.get("min_requests", 0),
                max_measure_s=cfg.get("max_measure_s"),
                stats=stats,
                stationary=cfg.get("stationary_start", False),  # users start mid-think, as in steady state
                lora=exp.get("lora"),  # {n, dist, s}: one adapter per user session
            )
        finally:
            if canary:
                canary.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await canary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", type=Path)
    ap.add_argument("--run-dir", type=Path, help="resume into an existing run directory")
    a = ap.parse_args()
    out = run_experiment(a.experiment, argv=["python", "-m", "cli.run", *sys.argv[1:]], run_dir=a.run_dir)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

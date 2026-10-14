"""Run one capacity experiment from a YAML file and record everything needed to reproduce it.

    PYTHONPATH=src python -m cli.run config/experiments/<name>.yaml [--run-dir results/<exp>/<run_id>]

Steps: write command / config / metadata / env → start the engine → capacity search (each load level U:
simulate U users, summarize, save levels/U=<n>.parquet) → summary.parquet + one row in results/runs.csv.
Re-running with --run-dir reuses every level already on disk (Studio restarts, interrupted runs).
Experiment keys: name, model | model_path, engine (preset name or inline), engine_args, workload,
prompts (corpus | words), slo_tiers | config/slo.yaml, pass_ratio, sampling, search, seed, results_dir,
replicas (optional, G3: {n, gpus, policy, long_threshold_tokens, long_replicas, chars_per_token}: n copies of
the engine, one per GPU, behind the replica router — measure/adapters/replicas.py; logs replica<i>.server.log,
router.server.log, requests.router.jsonl).
Optional `search` keys of a find-the-maximum run (plan param VALIDATE_SEARCH, scripts/plan_steps.py):
  tiers          search only these SLO tiers (every tier is still recorded per level)
  known          {U: {tier: attainment}} of an EARLIER run: reused, never run again (metadata reused_levels)
  deadline_stop  before a NEW level SESSION_DEADLINE - margin must leave room for it, else the search stops:
                 status "ok-partial" + bracket {tier: {pass, fail}} in metadata; summary + report still made
  confirm        re-measure each final passing U once more (other seed): levels/confirm_U=<n>.*
Optional `search` keys of a fixed run with repeats (plan param VALIDATE_REPEATS, plan final-l4-*):
  fixed, levels  the Us to measure (ascending), one engine start
  repeat_seeds   [1, 2, 3]: every U once per seed (another request stream each): levels/rep<seed>_U=<n>.*
                 (never levels/U=*: the base levels and the repeats stay apart); summary.parquet = mean per U;
                 deadline_stop ends the run cleanly (ok-partial) before a repeat that would not fit
Every level json also has client_lag_p99_ms / client_lag_max_ms (event-loop lag of this load generator).
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import signal
import sys
import time
from pathlib import Path

import httpx
import polars as pl

from measure.adapters.client import stream_chat, with_adapter
from measure.adapters.engine import Engine
from measure.adapters.gpu import GpuSampler
from measure.adapters.lag import lag_summary, sample_loop_lag
from measure.adapters.record import append_run_index, write_run_files
from measure.adapters.replicas import ReplicaSet
from measure.domain.metrics import prefix_hit_share, summarize
from measure.domain.repeats import rep_stem, repeat_jobs, repeat_users, summary_rows
from measure.domain.search import CapacitySearch, SearchStop, level_estimate_s, stop_before_deadline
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

    if exp.get("replicas"):  # G3: N engines, one per GPU, behind the replica router (client → router URL)
        engine = ReplicaSet(
            preset,
            python=python,
            model_path=model_path,
            log_dir=run_dir,
            spec=exp["replicas"],
            overrides=exp.get("engine_args"),
        )
    else:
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
            "gpu_count": int(os.environ.get("BENCH_GPU_COUNT", "1")),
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

    def run_level(users: int, stem: str, seed: int | None = None) -> dict:
        """One load level → levels/<stem>.{parquet,json,…}; reused when the files exist (resume)."""
        path = levels_dir / f"{stem}.parquet"
        if not path.exists():
            with GpuSampler(interval_s=search_cfg.get("gpu_interval_s", 0.5)) as gpu:
                window: dict = {}
                records = asyncio.run(
                    _simulate(engine.base_url, users, spec, prompts, exp, search_cfg, window, seed)
                )
            if gpu.rows:
                tag = stem.split("_U=")[0] if "_U=" in stem else ""  # "", "confirm" or "rep<seed>"
                gpu_name = f"gpu_U={users}.{tag}.parquet" if tag else f"gpu_U={users}.parquet"
                pl.DataFrame(gpu.rows).with_columns(pl.lit(users).alias("users")).write_parquet(
                    levels_dir / gpu_name
                )
            s = summarize(records, slos, window_s=window["window_s"])
            save_level(records, path, window, users=users)
            info = {
                "users": users,
                "attainment": s.attainment,
                "n": s.n,
                "n_failed": s.n_failed,
                "n_rejected": s.n_rejected,
                "reject_rate": s.reject_rate,
                "total_tps": s.total_tps,
                "window_s": window["window_s"],
                "prefix_hit": prefix_hit_share(records),
                "gpu": gpu.unavailable or "sampled",
                **lag_summary(window.get("client_lag", [])),
            }
            if seed is not None:
                info["seed"] = seed
            (levels_dir / f"{stem}.json").write_text(json.dumps(info))
            if seed is None:
                measured_now.append(users)
        return json.loads((levels_dir / f"{stem}.json").read_text())

    def measure(users: int) -> dict[str, float]:
        return run_level(users, f"U={users}")["attainment"]

    fixed = bool(search_cfg.get("fixed"))
    repeat_seeds: list[int] = list(search_cfg.get("repeat_seeds") or []) if fixed else []
    # a find-the-maximum run (VALIDATE_SEARCH): extra metadata (bracket, reused / confirm), deadline stop
    adaptive = not fixed and any(k in search_cfg for k in ("tiers", "known", "deadline_stop", "confirm"))
    deadline = os.environ.get("SESSION_DEADLINE")
    margin_s = float(search_cfg.get("deadline_margin_s") or os.environ.get("BENCH_DEADLINE_MARGIN_S") or 600)
    guard = (
        {"deadline": float(deadline), "margin_s": margin_s, "level_s": level_estimate_s(search_cfg)}
        if search_cfg.get("deadline_stop") and deadline
        else None
    )

    def level_guard(fn, stem_of):
        """`fn` that raises SearchStop when a new level would not fit before the session deadline."""
        if not guard:
            return fn
        return stop_before_deadline(
            fn, **guard, is_new=lambda u: not (levels_dir / f"{stem_of(u)}.json").exists()
        )

    confirm_seed = exp.get("seed", 0) + 1  # another sample of the same load: noise, not a different test

    def measure_confirm(users: int) -> dict[str, float]:
        return run_level(users, f"confirm_U={users}", confirm_seed)["attainment"]

    search: CapacitySearch | None = None
    stop_reason: str | None = None
    confirm: dict[str, dict] = {}
    old_term = None
    if search_cfg.get("deadline_stop"):  # `timeout` ends the step with SIGTERM: still write summary + bracket
        with contextlib.suppress(ValueError):  # not the main thread
            old_term = signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    users: dict[str, int] = {}
    rep_atts: dict[int, list[dict[str, float]]] = {}  # repeats run: U → attainment of each finished repeat
    try:
        with engine:
            engine.wait_ready(timeout_s=search_cfg.get("ready_timeout_s", 900))
            if fixed and repeat_seeds:  # given levels, each once per seed, ascending (final-l4-* plans)
                levels = sorted(search_cfg.get("levels") or [search_cfg["start"]])
                for u, seed in repeat_jobs(levels, repeat_seeds):
                    stem = rep_stem(seed, u)
                    one = level_guard(
                        lambda x, st=stem, sd=seed: run_level(x, st, sd)["attainment"], lambda _, st=stem: st
                    )
                    try:
                        rep_atts.setdefault(u, []).append(one(u))
                    except SearchStop as stop:  # no time for this repeat: stop cleanly, report what exists
                        stop_reason = str(stop)
                        break
                # the mean over the repeats of a U (the report's verdict also uses the spread); a U cut by
                # the deadline at its first repeat has no attainment and is skipped
                users = repeat_users(rep_atts, [slo.name for slo in slos], pass_ratio)
            elif fixed:  # given levels only (validation): no search below a failing U
                levels = sorted(search_cfg.get("levels") or [search_cfg["start"]])
                atts = {u: measure(u) for u in levels}  # one engine start for every level
                users = {
                    slo.name: max((u for u, a in atts.items() if a[slo.name] >= pass_ratio), default=0)
                    for slo in slos
                }
            else:
                wanted = search_cfg.get("tiers")
                searched = [slo.name for slo in slos if not wanted or slo.name in wanted]
                if not searched:
                    raise ValueError(f"search tiers {wanted} match none of {[slo.name for slo in slos]}")
                search = CapacitySearch(
                    level_guard(measure, lambda u: f"U={u}"),
                    pass_ratio,
                    start=search_cfg.get("start", 8),
                    max_users=search_cfg.get("max_users", 1024),
                    rel_tol=search_cfg.get("rel_tol", 0.05),
                    known={int(u): a for u, a in (search_cfg.get("known") or {}).items()},
                )
                users, stop_reason = search.search(searched)
                if search_cfg.get("confirm") and stop_reason is None:
                    confirm = _confirm(
                        search, users, pass_ratio, level_guard(measure_confirm, lambda u: f"confirm_U={u}")
                    )
        status = "ok-partial" if stop_reason else "ok"
    finally:
        if old_term is not None:
            signal.signal(signal.SIGTERM, old_term)
        rows = [json.loads(p.read_text()) for p in sorted(levels_dir.glob("U=*.json"))]
        if repeat_seeds:  # summary.parquet = the mean over the repeats of each U
            reps = [json.loads(p.read_text()) for p in sorted(levels_dir.glob("rep*_U=*.json"))]
            if reps:
                pl.DataFrame(summary_rows(reps, [slo.name for slo in slos])).write_parquet(
                    run_dir / "summary.parquet"
                )
        elif rows:
            pl.DataFrame(
                [
                    {
                        "users": r["users"],
                        "n": r["n"],
                        "n_failed": r["n_failed"],
                        "total_tps": r["total_tps"],
                        **{f"attainment_{k}": v for k, v in r["attainment"].items()},
                        **({"reject_rate": r["reject_rate"]} if "reject_rate" in r else {}),
                    }
                    for r in rows
                ]
            ).sort("users").write_parquet(run_dir / "summary.parquet")
        meta |= {"status": status, "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "users": users}
        if repeat_seeds:
            meta |= {
                "repeats": {
                    "seeds": repeat_seeds,
                    "levels": sorted(search_cfg.get("levels") or [search_cfg["start"]]),
                    "done": sorted(p.stem for p in levels_dir.glob("rep*_U=*.json")),
                },
                "stop_reason": stop_reason,
            }
        if adaptive and search is not None:
            meta |= {
                "bracket": search.bracket,  # {tier: {"pass": largest passing U, "fail": smallest failing U}}
                "stop_reason": stop_reason,
                "reused_levels": {str(u): search.results[u] for u in search.reused},
                "confirm": confirm,
            }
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


def _confirm(search: CapacitySearch, users: dict[str, int], pass_ratio: float, measure) -> dict[str, dict]:
    """Re-measure each tier's final passing U once more (other seed). Near the boundary the noise is ~±2 pt
    and levels are not always monotone: this only REPORTS whether the 2nd sample agrees (result unchanged)."""
    out: dict[str, dict] = {}
    samples: dict[int, dict[str, float]] = {}
    for tier, u in users.items():
        if u <= 0:
            continue
        try:
            if u not in samples:
                samples[u] = measure(u)
        except SearchStop as stop:
            out[tier] = {"U": u, "skipped": str(stop)}
            continue
        att = samples[u][tier]
        out[tier] = {
            "U": u,
            "attainment": att,
            "first": search.results[u][tier],
            "agrees": att >= pass_ratio,
        }
    return out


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


def _adapter_sender(http: httpx.AsyncClient, exp: dict):
    """The load's `send(messages, max_tokens, adapter)`: a user's LoRA adapter goes into the request the way
    the engine wants it, `exp["lora"]["style"]`: "sampling" (default, SGLang `lora_path`) | "model" (vLLM)."""
    style = (exp.get("lora") or {}).get("style", "sampling")

    async def send(messages, max_tokens, adapter):
        model, sampling = with_adapter(
            exp.get("served_model", "default"), exp.get("sampling"), adapter, style
        )
        return await stream_chat(
            http, model=model, messages=messages, max_tokens=max_tokens, sampling=sampling
        )

    return send


async def _simulate(
    base_url: str,
    users: int,
    spec: WorkloadSpec,
    prompts,
    exp: dict,
    cfg: dict,
    stats: dict,
    seed: int | None = None,
):
    limits = httpx.Limits(max_connections=users + 8, max_keepalive_connections=users + 8)
    async with httpx.AsyncClient(base_url=base_url, limits=limits, timeout=None) as http:
        send = _adapter_sender(http, exp)

        every_s = exp.get("canary", {}).get("every_s", 0)
        canary = (
            asyncio.create_task(_canary(http, exp, every_s, stats.setdefault("canary", [])))
            if every_s
            else None
        )
        lag = asyncio.create_task(sample_loop_lag(stats.setdefault("client_lag", [])))
        try:
            return await run_users(
                users,
                spec,
                prompts,
                send,
                warmup_s=cfg.get("warmup_s", 30),
                measure_s=cfg.get("measure_s", 120),
                seed=exp.get("seed", 0) if seed is None else seed,
                start_spread_s=cfg.get("start_spread_s"),  # default: the spec's mean think time
                min_requests=cfg.get("min_requests", 0),
                max_measure_s=cfg.get("max_measure_s"),
                stats=stats,
                stationary=cfg.get("stationary_start", False),  # users start mid-think, as in steady state
                lora=exp.get("lora"),  # {n, dist, s}: one adapter per user session
            )
        finally:
            lag.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await lag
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

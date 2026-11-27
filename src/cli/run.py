"""Run one capacity experiment from a YAML file and record everything needed to reproduce it.

    PYTHONPATH=src python -m cli.run configs/experiments/<name>.yaml [--run-dir results/<exp>/<run_id>]

Steps: write command / config / metadata / env → start the engine → capacity search (each load level U:
simulate U users, summarize, save levels/U=<n>.parquet) → summary.parquet + one row in results/runs.csv.
Re-running with --run-dir reuses every FINISHED level on disk (its json written; Studio restarts, interrupted
runs, Modal preemptions); a level cut mid-way is measured again.
Experiment keys: name, model | model_path, engine (preset name or inline), engine_args, workload,
prompts (corpus | words), slo_tiers | configs/slo.yaml, pass_ratio, sampling, search, seed, results_dir,
replicas (optional, G3: {n, gpus, policy, long_threshold_tokens, long_replicas, chars_per_token}: n copies of
the engine, one per GPU, behind the replica router — measure/replicas.py; logs replica<i>.server.log,
router.server.log, requests.router.jsonl; replicas.metrics_every_s: each replica's /metrics sampled during a
level → levels/metrics_U=<n>.parquet, measure/prom_io.py; replicas.router "sglang": SGLang's own router).
Optional `search` keys of a find-the-maximum run (plan param VALIDATE_SEARCH, scripts/ops/plan_steps.py):
  tiers          search only these SLO tiers (every tier is still recorded per level)
  known          {U: {tier: attainment}} of an EARLIER run: reused, never run again (metadata reused_levels)
  deadline_stop  before a NEW level SESSION_DEADLINE - margin must leave room for it, else the search stops:
                 status "ok-partial" + bracket {tier: {pass, fail}} in metadata; summary + report still made
  confirm        re-measure each final passing U once more (other seed): levels/confirm_U=<n>.*
  below_start    false: a failing `start` ends the tier at 0 (bracket fail = start), no probe of U = 1
Optional `search` keys of a fixed run with repeats (plan param VALIDATE_REPEATS, plan final-l4-*):
  fixed, levels  the Us to measure (ascending), one engine start
  repeat_seeds   [1, 2, 3]: every U once per seed (another request stream each): levels/rep<seed>_U=<n>.*
                 (never levels/U=*: the base levels and the repeats stay apart); summary.parquet = mean per U;
                 deadline_stop ends the run cleanly (ok-partial) before a repeat that would not fit
Optional `sidecars` (plan param VALIDATE_SIDECAR, note 26): [{kind, model | model_path, engine, engine_args,
port, rate_per_s, input_tokens, limit_p95_ms | max_tokens, image_px}]: other models on the SAME GPU, started
BEFORE the LLM engine, in list order (SGLang sizes its memory pool from the free memory at start), and stopped
after it; logs sidecar<i>.server.log. During every measured level each sidecar gets its own load
(measure/sidecar.py): kind embedding = open-loop Poisson /v1/embeddings →
levels/sidecar/<stem>.embed.json; kind vlm = open-loop Poisson streamed chat requests with one image →
levels/sidecar/<stem>.vlm.json (the k-th sidecar of a kind, k > 0: <stem>.embed<k>.json / <stem>.vlm<k>.json).
Without `sidecars` nothing of this runs (every earlier experiment).
A workload with class `vlm` (configs/workloads/vlm-images.yaml, note 28): the users themselves send image
requests (one seeded synthetic image + the class's text each, measure/vlm.py ImagePrompts); in_tok of
those records counts the text tokens only (+ ~1024 image tokens each). Other workloads: unchanged.
Every level json also has client_lag_p99_ms / client_lag_max_ms (event-loop lag of this load generator).
Optional `search.workers` K (plan param VALIDATE_WORKERS; default 1 = one process, as every earlier run): the
U users run in K spawned processes (user i → process i % K, measure/workers_io.py), same users, same
window, merged outputs; the client lag is pooled over all processes; level json + metadata get "workers".
Optional `telemetry` (plan param VALIDATE_TELEMETRY; true or {interval_s, noise_gate, idle_util_max_pct,
idle_s}, measure/telemetry.py; unset = nothing of this runs, every earlier run): per level, every
interval_s one nvidia-smi read (util gpu / memory, SM and memory clocks, power, throttle reasons) →
levels/smi_U=<n>[.tag].parquet, and engine / client process CPU % and RSS + the client's worst event-loop
lag of that second → levels/host_U=<n>[.tag].parquet; the level json gets "telemetry" (per-GPU and process
summaries over the measured window, client_location, seconds with lag > 50 ms over the whole level like
client_lag_p99_ms). Noise gate (noise_gate,
default on): before the first engine starts the GPUs are read for idle_s (idle at start?), after the last
stops once more → <run>/noise.jsonl; metadata.json gets "noise" {label clean | noisy | unchecked, reasons,
gpu_models, …} and "telemetry" {client_location, client_lag_edge_U}. No nvidia-smi or /proc: recorded as
unavailable, the run goes on.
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

from measure.client import adapter_sender, stream_chat
from measure.embed import EMBED_P95_LIMIT_MS, embed_summary
from measure.engine import Engine
from measure.gpu import GpuSampler
from measure.lag import lag_summary, sample_loop_lag
from measure.metrics import prefix_hit_share, summarize
from measure.noise import noise_verdict
from measure.prom_io import PromSampler
from measure.record import append_run_index, write_run_files
from measure.repeats import rep_stem, repeat_jobs, repeat_users, summary_rows
from measure.replicas import ReplicaSet
from measure.search import CapacitySearch, SearchStop, level_estimate_s, stop_before_deadline
from measure.sidecar import LOADS, embed_texts
from measure.telemetry import (
    host_summary,
    in_window,
    lag_edge,
    lag_seconds,
    smi_summary,
    telemetry_settings,
)
from measure.telemetry_io import (
    TelemetrySampler,
    append_noise,
    client_location,
    noise_snapshot,
    read_noise,
)
from measure.users import in_measure_window, run_users
from measure.vlm import VLM_CLASS, ImagePrompts, vlm_summary
from measure.workers_io import run_workers
from shared.config import CONFIG_DIR, load_experiment, load_slos, read_yaml
from shared.types import SLO
from workload.spec.spec import WorkloadSpec

ROOT = Path(__file__).resolve().parents[2]


class WordPrompts:
    """Placeholder text of the right length (tests / smoke runs without a tokenizer)."""

    def message(self, kind, n_tok, rng):
        return " ".join([kind] * n_tok)


def _prompts(exp: dict, model_entry: dict | None, spec: WorkloadSpec | None = None):
    """The load's prompt builder; a workload with class `vlm` (image requests, note 28) gets ImagePrompts
    around it (that class only: every other class's text is built exactly as before)."""
    prompts = _text_prompts(exp, model_entry)
    if spec is not None and any(c.name == VLM_CLASS for c in spec.classes):
        return ImagePrompts(prompts)
    return prompts


def _text_prompts(exp: dict, model_entry: dict | None):
    if exp.get("prompts", "corpus") == "words":
        return WordPrompts()
    from workload.corpus.build import load_corpus
    from workload.spec.prompts import PromptBuilder
    from workload.spec.tokenizer import load_tokenizer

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


def _preset(engine) -> dict:
    return engine if isinstance(engine, dict) else read_yaml(CONFIG_DIR / "engines" / f"{engine}.yaml")


@contextlib.contextmanager
def _with_sidecars(engine, sidecars: list[Engine], ready_s: float):
    """The sidecars first, each healthy before the next starts, then `engine`; stopped in reverse order.
    Without sidecars this is `with engine:`."""
    with contextlib.ExitStack() as stack:
        for side in sidecars:
            stack.enter_context(side).wait_ready(timeout_s=ready_s)
        stack.enter_context(engine)
        yield engine


@contextlib.contextmanager
def _side_loads(sides: list[tuple[dict, Engine, list[str]]], seed: int):
    """One running load per sidecar during one level (an empty list without sidecars)."""
    with contextlib.ExitStack() as stack:
        yield [
            stack.enter_context(
                LOADS[s["kind"]](
                    eng.base_url,
                    texts,
                    s["rate_per_s"],
                    seed + i,
                    **{k: s[k] for k in ("max_tokens", "image_px") if k in s},  # kind vlm
                )
            )
            for i, (s, eng, texts) in enumerate(sides)
        ]


def _side_summary(spec: dict, calls: list, bounds: tuple) -> dict:
    """levels/sidecar/<stem>.<kind>.json of one sidecar and level: the calls sent in the LLM's window."""
    if spec["kind"] == "vlm":
        out = vlm_summary(calls, *bounds)
        keys = ("kind", "model", "rate_per_s", "input_tokens", "max_tokens", "image_px")
    else:
        out = embed_summary(calls, *bounds, spec.get("limit_p95_ms", EMBED_P95_LIMIT_MS))
        keys = ("kind", "model", "rate_per_s", "input_tokens")
    return out | {k: spec.get(k) for k in keys}


def _slos(exp: dict) -> tuple[list[SLO], float]:
    if "slo_tiers" in exp:
        return [
            SLO(n, t["ttft_s"], t["tpot_s"], tuple(sorted(t.get("ttft_by_class", {}).items())))
            for n, t in exp["slo_tiers"].items()
        ], exp["pass_ratio"]
    slos, ratio = load_slos()
    return slos, exp.get("pass_ratio", ratio)


def level_done(levels_dir: Path, stem: str) -> bool:
    """A level is finished when its json exists: it is written LAST, after the parquet. A level cut mid-way (a
    preemption, a kill) has at most the parquet and is measured again instead of failing the resume."""
    return (levels_dir / f"{stem}.json").exists() and (levels_dir / f"{stem}.parquet").exists()


def resume_meta(env) -> dict:
    """metadata.json keys of a run inside a resumable launch (BENCH_RESUME=1, Modal; scripts/ops/run_plan.sh):
    resumed (restarted after a preemption) + restarts. Nothing otherwise: other metadata is unchanged."""
    if env.get("BENCH_RESUME") != "1":
        return {}
    n = int(env.get("BENCH_RESTARTS") or 0)
    return {"resumed": n > 0, "restarts": n}


def run_experiment(exp_path: Path, argv: list[str], run_dir: Path | None = None) -> dict:
    exp = load_experiment(exp_path)
    model_path, model_entry = _model(exp)
    preset = _preset(exp["engine"])
    spec = WorkloadSpec.from_yaml(Path(exp["workload"]).read_text())
    slos, pass_ratio = _slos(exp)
    search_cfg = exp.get("search", {})
    # BENCH_RESULTS_DIR: dry runs / tests keep runs.csv and default run dirs out of the repo's results/
    results = Path(exp.get("results_dir") or os.environ.get("BENCH_RESULTS_DIR") or ROOT / "results")
    run_dir = run_dir or results / exp["name"] / time.strftime("%Y%m%d-%H%M%S")
    prompts = _prompts(exp, model_entry, spec)
    load_workers = int(search_cfg.get("workers") or 1)
    if load_workers < 1:
        raise ValueError(f"search.workers must be >= 1, got {load_workers}")
    python = os.environ.get("ENGINE_PYTHON", sys.executable)
    tele = telemetry_settings(exp.get("telemetry"))  # None = off: nothing below runs (every earlier run)
    where = client_location(os.environ) if tele else ""

    metrics_every_s = (exp.get("replicas") or {}).get("metrics_every_s")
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
    sides = [  # (spec, engine, input texts) of each sidecar model on this GPU (VALIDATE_SIDECAR)
        (
            s,
            Engine(
                _preset(s["engine"]),
                python=python,
                model_path=_model(s)[0],
                port=s.get("port") or 0,
                log_path=run_dir / f"sidecar{i}.server.log",
                overrides=s.get("engine_args"),
            ),
            embed_texts(prompts, s["input_tokens"], seed=i, klass="chat" if s["kind"] == "vlm" else "rag"),
        )
        for i, s in enumerate(exp.get("sidecars") or [])
    ]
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
            "workers": load_workers,  # load-generator processes (1 = the single-process client)
            **resume_meta(os.environ),
            **({"sidecar_cmds": [eng.command for _, eng, _ in sides]} if sides else {}),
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
        if not level_done(levels_dir, stem):
            level_seed = exp.get("seed", 0) if seed is None else seed
            wall0, perf0 = time.time(), time.perf_counter()  # window bounds are perf_counter s: → epoch
            window: dict = {}
            sampler = TelemetrySampler(tele["interval_s"], lag=window) if tele else None
            prom = (  # replicas.metrics_every_s (plan l40s-box-routing): each replica's /metrics, per level
                PromSampler(engine.replica_urls, metrics_every_s)
                if metrics_every_s
                else contextlib.nullcontext()
            )
            with (
                GpuSampler(interval_s=search_cfg.get("gpu_interval_s", 0.5), telemetry=sampler) as gpu,
                _side_loads(sides, level_seed) as side_loads,
                prom,
            ):
                records = asyncio.run(
                    _simulate(
                        engine.base_url, users, spec, prompts, exp, search_cfg, window, seed, load_workers
                    )
                )
            tag = stem.split("_U=")[0] if "_U=" in stem else ""  # "", "confirm" or "rep<seed>"
            if gpu.rows:
                gpu_name = f"gpu_U={users}.{tag}.parquet" if tag else f"gpu_U={users}.parquet"
                pl.DataFrame(gpu.rows).with_columns(pl.lit(users).alias("users")).write_parquet(
                    levels_dir / gpu_name
                )
            if metrics_every_s and prom.rows:
                name = f"metrics_U={users}.{tag}.parquet" if tag else f"metrics_U={users}.parquet"
                pl.DataFrame(prom.rows, infer_schema_length=None).with_columns(
                    pl.lit(users).alias("users")
                ).write_parquet(levels_dir / name)
            if sampler is not None:
                for kind, rows in (("smi", sampler.smi_rows), ("host", sampler.host_rows)):
                    if rows:
                        name = f"{kind}_U={users}.{tag}.parquet" if tag else f"{kind}_U={users}.parquet"
                        pl.DataFrame(rows, infer_schema_length=None).with_columns(
                            pl.lit(users).alias("users")
                        ).write_parquet(levels_dir / name)
            seen: dict[str, int] = {}  # kind → sidecars of that kind written so far (file suffix)
            for (side_spec, _, _), load in zip(sides, side_loads, strict=True):
                # own folder: the level globs (U=*.json, rep*_U=*.json, *.json) never see these files
                (levels_dir / "sidecar").mkdir(exist_ok=True)
                bounds = (window.get("window_start"), window.get("window_end"))
                kind = side_spec["kind"]
                k, seen[kind] = seen.get(kind, 0), seen.get(kind, 0) + 1
                name = f"{stem}.{'vlm' if kind == 'vlm' else 'embed'}{k or ''}.json"
                (levels_dir / "sidecar" / name).write_text(
                    json.dumps(
                        _side_summary(side_spec, load.calls, bounds) | {"users": users, "seed": level_seed}
                    )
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
            if "window_start" in window and "window_end" in window:
                # the measured window in epoch s: lines up server-side series (Dynamo /metrics)
                info["window_epoch"] = [
                    round(wall0 + window[k] - perf0, 3) for k in ("window_start", "window_end")
                ]
            if load_workers > 1:  # absent = 1 process (every run before multi-process load)
                info["workers"] = load_workers
            if sampler is not None:  # VALIDATE_TELEMETRY: summaries over the measured window
                bounds = (window.get("window_start"), window.get("window_end"))
                info["telemetry"] = {
                    "interval_s": tele["interval_s"],
                    **sampler.status(),
                    "client_location": where,
                    "gpus": smi_summary(in_window(sampler.smi_rows, *bounds)),
                    "host": host_summary(in_window(sampler.host_rows, *bounds)),
                    **lag_seconds(window.get("client_lag", []), window.get("client_lag_t", [])),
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
        return stop_before_deadline(fn, **guard, is_new=lambda u: not level_done(levels_dir, stem_of(u)))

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
        if tele and tele["noise_gate"]:  # before ANY engine (sidecars too) starts: is the GPU idle?
            append_noise(run_dir, noise_snapshot("before", idle_s=tele["idle_s"]))
        with _with_sidecars(engine, [eng for _, eng, _ in sides], search_cfg.get("ready_timeout_s", 900)):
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
                    probe_below=search_cfg.get("below_start", True),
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
        if tele:
            every = [json.loads(p.read_text()) for p in sorted(levels_dir.glob("*U=*.json"))]
            meta["telemetry"] = {
                "interval_s": tele["interval_s"],
                "client_location": where,
                "client_lag_edge_U": lag_edge(every),  # smallest U with client lag p99 > 50 ms (None: none)
            }
            if tele["noise_gate"]:  # the engines are stopped here: one more read, then the run's label
                append_noise(run_dir, noise_snapshot("after"))
                meta["noise"] = noise_verdict(read_noise(run_dir), tele["idle_util_max_pct"])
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


_adapter_sender = adapter_sender  # the load's sender (measure/client.py; cli.best_case, tests)


def _users_kwargs(exp: dict, cfg: dict, seed: int | None) -> dict:
    """run_users' load options of a level (one process or each worker of a multi-process level)."""
    return {
        "warmup_s": cfg.get("warmup_s", 30),
        "measure_s": cfg.get("measure_s", 120),
        "seed": exp.get("seed", 0) if seed is None else seed,
        "start_spread_s": cfg.get("start_spread_s"),  # default: the spec's mean think time
        "min_requests": cfg.get("min_requests", 0),
        "max_measure_s": cfg.get("max_measure_s"),
        "stationary": cfg.get("stationary_start", False),  # users start mid-think, as in steady state
        "lora": exp.get("lora"),  # {n, dist, s}: one adapter per user session
    }


async def _simulate(
    base_url: str,
    users: int,
    spec: WorkloadSpec,
    prompts,
    exp: dict,
    cfg: dict,
    stats: dict,
    seed: int | None = None,
    workers: int = 1,
):
    if workers > 1:
        return await _simulate_workers(base_url, users, spec, prompts, exp, cfg, stats, seed, workers)
    limits = httpx.Limits(max_connections=users + 8, max_keepalive_connections=users + 8)
    async with httpx.AsyncClient(base_url=base_url, limits=limits, timeout=None) as http:
        send = _adapter_sender(http, exp)

        every_s = exp.get("canary", {}).get("every_s", 0)
        canary = (
            asyncio.create_task(_canary(http, exp, every_s, stats.setdefault("canary", [])))
            if every_s
            else None
        )
        lag = asyncio.create_task(
            sample_loop_lag(stats.setdefault("client_lag", []), times=stats.setdefault("client_lag_t", []))
        )
        try:
            return await run_users(users, spec, prompts, send, **_users_kwargs(exp, cfg, seed), stats=stats)
        finally:
            lag.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await lag
            if canary:
                canary.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await canary


async def _simulate_workers(
    base_url: str,
    users: int,
    spec: WorkloadSpec,
    prompts,
    exp: dict,
    cfg: dict,
    stats: dict,
    seed: int | None,
    workers: int,
):
    """The same level as _simulate over `workers` processes; the canary stays here (one, not per worker)."""
    job = {
        "base_url": base_url,
        "n_users": users,
        "spec": spec,
        "prompts": prompts,
        "exp": {k: exp[k] for k in ("served_model", "sampling", "lora") if k in exp},
        "users_kwargs": _users_kwargs(exp, cfg, seed),
    }
    every_s = exp.get("canary", {}).get("every_s", 0)
    async with httpx.AsyncClient(base_url=base_url, timeout=None) as http:
        canary = (
            asyncio.create_task(_canary(http, exp, every_s, stats.setdefault("canary", [])))
            if every_s
            else None
        )
        try:
            records, merged = await run_workers(workers, job)
        finally:
            if canary:
                canary.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await canary
    stats.update(merged)
    return records


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", type=Path)
    ap.add_argument("--run-dir", type=Path, help="resume into an existing run directory")
    a = ap.parse_args()
    out = run_experiment(a.experiment, argv=["python", "-m", "cli.run", *sys.argv[1:]], run_dir=a.run_dir)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

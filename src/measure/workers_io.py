"""Multi-process load generator: U users over K worker processes (spawn), one asyncio loop (one core) each.

    records, stats = await run_workers(k, job)      # job: see users_load; stats as run_users fills them

Why (note 16 §9.4): on 4 x L4 one load-generator process ran late (client_lag p99 42.6 ms at U = 800, gate
50 ms), so requests waited in the client, not in the engine. Default stays ONE process (cli.run without
`search.workers`); this module runs only for workers > 1.

How: the parent spawns K workers (user i → worker i % K, measure/workers.py); each unpickles the job,
says ready; when all are ready the parent sets one start time t0 (perf_counter: system-wide monotonic on
Linux / macOS, so every process reads the same clock) and each worker runs its users from t0. The parent
decides the window end with run_users' rule over the in-window counts of ALL workers and sends the same end
to every worker; each worker returns every record + its event-loop lag samples, the parent merges them.
Failures are loud: a worker that raises or dies fails the level (WorkerFailed); the parent's KeyboardInterrupt
(`timeout --signal=INT`), SystemExit (SIGTERM) or any error stops every worker (stop event, then terminate).
Workers ignore SIGINT themselves (the parent owns shutdown) and exit when the parent is gone.
"""

from __future__ import annotations

import asyncio
import contextlib
import multiprocessing as mp
import os
import queue
import signal
import time
import traceback
from collections.abc import Awaitable, Callable

import httpx

from measure.client import adapter_sender
from measure.lag import sample_loop_lag
from measure.users import WaitEnd, run_users
from measure.workers import merge_parts, split_users, window_done
from shared.types import RequestRecord

LoadFn = Callable[[dict, list[int], float, WaitEnd, dict], Awaitable[None]]  # job, uids, t0, wait_end, stats
START_MARGIN_S = 0.2  # t0 a little after "all ready": every worker sees the start before it comes
POLL_S = 0.05
READY_TIMEOUT_S = 600.0  # spawn + import + unpickle (tokenizer, corpus) of every worker
JOIN_TIMEOUT_S = 15.0


class WorkerFailed(RuntimeError):
    """A load worker raised, died or never got ready: the level is not valid (users would be missing)."""


async def users_load(job: dict, uids: list[int], t0: float, wait_end: WaitEnd, stats: dict) -> None:
    """The real load of one worker: its users of run_users against job["base_url"].
    job: base_url, n_users, spec, prompts, exp (served_model, sampling, lora), users_kwargs (run_users'
    warmup_s, measure_s, seed, start_spread_s, min_requests, max_measure_s, stationary, lora)."""
    n = len(uids) + 8
    limits = httpx.Limits(max_connections=n, max_keepalive_connections=n)
    async with httpx.AsyncClient(base_url=job["base_url"], limits=limits, timeout=None) as http:
        await run_users(
            job["n_users"],
            job["spec"],
            job["prompts"],
            adapter_sender(http, job["exp"]),
            **job["users_kwargs"],
            stats=stats,
            uids=uids,
            t0=t0,
            wait_end=wait_end,
        )


class _Control:
    """Shared state of one level (spawn-safe primitives, passed to each worker at start)."""

    def __init__(self, ctx, k: int, need_count: bool):
        self.ready, self.out = ctx.Queue(), ctx.Queue()
        self.start, self.stop = ctx.Event(), ctx.Event()
        self.t0, self.t_end = ctx.Value("d", 0.0, lock=False), ctx.Value("d", 0.0, lock=False)
        self.counts = ctx.Array("q", k, lock=False)  # in-window sends per worker (only with min_requests)
        self.need_count = need_count
        self.parent_pid = os.getpid()


def _worker_main(idx: int, uids: list[int], job: dict, load_fn: LoadFn, ctl: _Control) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # `timeout --signal=INT` hits the group: the parent stops us
    try:
        stats: dict = {}
        asyncio.run(_worker(idx, uids, job, load_fn, ctl, stats))
        part = {
            "all_records": stats.get("all_records", []),
            "client_lag": stats.get("client_lag", []),
            "client_lag_t": stats.get("client_lag_t", []),  # tick times (perf_counter): per-second lag
        }
        ctl.out.put(("ok", idx, part))
    except BaseException:
        ctl.out.put(("error", idx, traceback.format_exc()))
        raise SystemExit(1) from None


def _parent_gone(ctl: _Control) -> bool:
    return os.getppid() != ctl.parent_pid


async def _worker(idx: int, uids: list[int], job: dict, load_fn: LoadFn, ctl: _Control, stats: dict) -> None:
    ctl.ready.put(idx)
    while not ctl.start.is_set():
        if ctl.stop.is_set():  # the parent gave up before the start (another worker failed)
            return
        if _parent_gone(ctl):
            raise RuntimeError("load parent is gone")
        await asyncio.sleep(0.01)

    async def wait_end(in_window: Callable[[], int]) -> float:
        while not ctl.stop.is_set():
            if ctl.need_count:
                ctl.counts[idx] = in_window()
            if _parent_gone(ctl):
                raise RuntimeError("load parent is gone")
            await asyncio.sleep(POLL_S)
        return ctl.t_end.value

    lag = asyncio.create_task(
        sample_loop_lag(stats.setdefault("client_lag", []), times=stats.setdefault("client_lag_t", []))
    )
    try:
        await load_fn(job, uids, ctl.t0.value, wait_end, stats)
    finally:
        lag.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await lag


class _Collector:
    """The parent's view of the workers: results, readiness, and loud failure."""

    def __init__(self, procs: list, ctl: _Control):
        self.procs, self.ctl = procs, ctl
        self.ready: set[int] = set()
        self.parts: dict[int, dict] = {}
        self.exit_grace_s = 5.0  # an exited worker's report is in the pipe by then

    def _take(self, item) -> None:
        kind, idx, payload = item
        if kind == "error":
            raise WorkerFailed(f"load worker {idx} failed:\n{payload}")
        self.parts[idx] = payload

    def poll(self) -> None:
        """Drain both queues; WorkerFailed for an error report or a worker that died without a result."""
        with contextlib.suppress(queue.Empty):
            while True:
                self.ready.add(self.ctl.ready.get_nowait())
        with contextlib.suppress(queue.Empty):
            while True:
                self._take(self.ctl.out.get_nowait())
        for idx, p in enumerate(self.procs):
            if idx in self.parts or p.exitcode is None:
                continue
            # it exited: its report (error or result) is flushed into the pipe before exit, or there is none
            until = time.monotonic() + self.exit_grace_s
            while idx not in self.parts and time.monotonic() < until:
                with contextlib.suppress(queue.Empty):
                    self._take(self.ctl.out.get(timeout=0.5))
            if idx not in self.parts:
                raise WorkerFailed(f"load worker {idx} exited (code {p.exitcode}) without a result")


async def run_workers(
    k: int,
    job: dict,
    load_fn: LoadFn = users_load,
    ready_timeout_s: float = READY_TIMEOUT_S,
    on_start: Callable[[float], None] | None = None,
    stop: asyncio.Event | None = None,
) -> tuple[list[RequestRecord], dict]:
    """Run job["n_users"] users over k spawned processes → (records sent in the window, stats) exactly as
    one run_users call returns them (stats: window_s, window_start, window_end, all_records, client_lag).
    Background-load use (plan l40s-box-side-channel): on_start(t0) is called with the shared start
    (perf_counter s) once every worker is ready; `stop` set → the window ends now (else its own rule)."""
    kw = job["users_kwargs"]
    warmup_s, measure_s = kw.get("warmup_s", 30), kw.get("measure_s", 120)
    min_requests = kw.get("min_requests", 0) or 0
    cap = kw.get("max_measure_s") if kw.get("max_measure_s") is not None else 4 * measure_s
    ctx = mp.get_context("spawn")
    splits = split_users(job["n_users"], k)
    ctl = _Control(ctx, len(splits), need_count=min_requests > 0)
    procs = [
        ctx.Process(target=_worker_main, args=(i, uids, job, load_fn, ctl), name=f"loadgen-{i}", daemon=True)
        for i, uids in enumerate(splits)
    ]
    col = _Collector(procs, ctl)
    try:
        for p in procs:
            p.start()
        ready_by = time.monotonic() + ready_timeout_s
        while len(col.ready) < len(procs):
            col.poll()
            if time.monotonic() > ready_by:
                raise WorkerFailed(
                    f"load workers not ready after {ready_timeout_s:.0f} s: {sorted(col.ready)}"
                )
            await asyncio.sleep(POLL_S)
        t0 = time.perf_counter() + START_MARGIN_S
        ctl.t0.value = t0
        ctl.start.set()
        if on_start is not None:
            on_start(t0)
        window_start = t0 + warmup_s
        while not (stop is not None and stop.is_set()) and not window_done(
            time.perf_counter(), window_start, measure_s, cap, sum(ctl.counts), min_requests
        ):
            col.poll()
            await asyncio.sleep(POLL_S)
        t_end = time.perf_counter()
        ctl.t_end.value = t_end
        ctl.stop.set()
        while len(col.parts) < len(procs):
            col.poll()
            await asyncio.sleep(POLL_S)
    finally:
        _shutdown(procs, ctl)
    return merge_parts([col.parts[i] for i in range(len(procs))], window_start, t_end)


def _shutdown(procs: list, ctl: _Control) -> None:
    """Stop every worker: the stop event first (they end their users), then terminate / kill stragglers."""
    if not ctl.stop.is_set():
        ctl.t_end.value = time.perf_counter()
        ctl.stop.set()
    started = [p for p in procs if p.pid is not None]
    until = time.monotonic() + JOIN_TIMEOUT_S
    for p in started:
        p.join(timeout=max(0.0, until - time.monotonic()))
    for p in started:
        if p.is_alive():
            p.terminate()
            p.join(timeout=5)
        if p.is_alive():
            p.kill()
            p.join(timeout=5)

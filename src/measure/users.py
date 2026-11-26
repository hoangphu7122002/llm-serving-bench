"""Closed-loop user simulator: U users, each running multi-turn chat sessions with think time.

Each user: wait a random start offset (users don't arrive in the same second) → sample a session from the
workload spec → for every turn, build a message of the planned length, send the WHOLE conversation (real
previous answers included), wait for the streamed answer, think Z seconds, continue; when the session ends,
start a new one; a failed turn ends the session too, after a back-off (Retry-After, else Z).
Only requests *sent* inside the measurement window (after warm-up) are returned (`stats` gets all of them,
for the answers file). The window
lasts at least measure_s and is extended until min_requests were sent, up to max_measure_s — with think
times of tens of seconds, a short window sees each user only once and measures a burst, not a steady state.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import random
import statistics
import time
from collections.abc import Awaitable, Callable, Sequence

from shared.types import RequestRecord
from workload.spec.domain.sampler import sample_session
from workload.spec.domain.spec import WorkloadSpec

Send = Callable[
    [list[dict], int, str | None], Awaitable[tuple[RequestRecord, str]]
]  # messages, max_tokens, adapter
WaitEnd = Callable[[Callable[[], int]], Awaitable[float]]  # in_window count → window end (multi-process)


def pick_adapter(rng: random.Random, n: int, dist: str, s: float = 1.0) -> str | None:
    """The LoRA adapter a user keeps for its whole session: a0 … a{n-1}; None when n == 0 (base model).

    uniform: every adapter equally likely; zipf: adapter i has weight 1 / (i + 1)^s (a0 = popular)."""
    if n == 0:
        return None
    if dist == "uniform":
        return f"a{rng.randrange(n)}"
    if dist == "zipf":
        return f"a{rng.choices(range(n), weights=[1 / (i + 1) ** s for i in range(n)])[0]}"
    raise ValueError(f"unknown lora dist {dist!r} (zipf | uniform)")


def mean_think_s(spec: WorkloadSpec, samples: int = 200, seed: int = 0) -> float:
    rng = random.Random(seed)
    return statistics.mean(t.think_s for _ in range(samples) for t in sample_session(spec, rng).turns)


def stationary_delays(spec: WorkloadSpec, n_users: int, seed: int = 0, pool: int = 5000) -> list[float]:
    """First-request delays that put the users in steady state from t = 0.

    In steady state a user is (almost always) in the middle of a think time; which one is length-biased
    (a long Z covers more of the clock) and the part still to wait is uniform over it:
    delay = U · Z*, Z* drawn with probability ∝ Z. Starting everyone "fresh" instead (uniform spread over
    the mean Z) lets the short thinkers cycle many times before the long ones return: run #3b's
    validation saw 0.92 req/s vs the steady-state 0.60 and a mean C of 6.1 vs ~4."""
    rng = random.Random(seed)
    zs = [t.think_s for _ in range(pool) for t in sample_session(spec, rng).turns][:pool]
    if not any(zs):  # Z = 0 (closed loop at fixed C): nobody waits
        return [0.0] * n_users
    picks = rng.choices(zs, weights=zs, k=n_users)
    return [z * rng.random() for z in picks]


FOLLOWUP_KIND = (
    "chat"  # later turns are plain questions; the class template (e.g. a <document>) is turn 1 only
)


def _kind(class_name: str, turn: int) -> str:
    return class_name if turn == 0 else FOLLOWUP_KIND


def prompt_sha(messages: list[dict]) -> str:
    """Stable id of a conversation: with a fixed seed, turn-1 prompts repeat across configs (paired)."""
    return hashlib.sha1(json.dumps(messages, sort_keys=True).encode()).hexdigest()[:16]


def failure_backoff_s(record: RequestRecord, think_s: float) -> float:
    """How long a user waits after a failed turn: the server's Retry-After when given, else think_s."""
    return record.retry_after_s if record.retry_after_s >= 0 else think_s


async def _wait_or_stopped(stop: asyncio.Event, seconds: float) -> bool:
    """Wait `seconds`; True when the run stopped meanwhile (the user leaves)."""
    try:
        await asyncio.wait_for(stop.wait(), timeout=seconds)
        return True
    except TimeoutError:
        return False


async def _user(
    uid: int,
    spec: WorkloadSpec,
    prompts,
    send: Send,
    rng: random.Random,
    start_delay_s: float,
    stop: asyncio.Event,
    out: list[RequestRecord],
    lora: dict | None = None,
) -> None:
    try:
        await asyncio.wait_for(stop.wait(), timeout=start_delay_s)
        return  # stopped before this user even arrived
    except TimeoutError:
        pass
    while not stop.is_set():
        session = sample_session(spec, rng)
        # one adapter per session; drawn only with LoRA on, so the rng stream is unchanged without it
        adapter = pick_adapter(rng, lora["n"], lora["dist"], lora.get("s", 1.0)) if lora else None
        messages: list[dict] = []
        for i, turn in enumerate(session.turns):
            if stop.is_set():
                return
            messages.append(
                {"role": "user", "content": prompts.message(_kind(session.class_name, i), turn.new_tok, rng)}
            )
            sha = prompt_sha(messages)
            record, answer = await send(messages, turn.out_tok, adapter)
            out.append(
                dataclasses.replace(
                    record,
                    in_tok=turn.context_tok,
                    user=uid,
                    klass=session.class_name,
                    turn=i,
                    out_tok=turn.out_tok,
                    answer=answer,
                    prompt_sha=sha,
                    adapter=adapter or "",
                )
            )
            if record.status != "ok":
                # a failed turn ends the session; the user backs off before a fresh one (otherwise a fast
                # 503 is a tight retry loop): Retry-After if the server sent one, else this turn's think
                # time (already drawn: the rng stream, so every later session, is unchanged)
                if await _wait_or_stopped(stop, failure_backoff_s(record, turn.think_s)):
                    return
                break
            messages.append({"role": "assistant", "content": answer})
            if await _wait_or_stopped(stop, turn.think_s):
                return


async def run_users(
    n_users: int,
    spec: WorkloadSpec,
    prompts,
    send: Send,
    warmup_s: float,
    measure_s: float,
    seed: int = 0,
    start_spread_s: float | None = None,
    min_requests: int = 0,
    max_measure_s: float | None = None,
    stats: dict | None = None,
    stationary: bool = False,
    lora: dict | None = None,
    uids: Sequence[int] | None = None,
    t0: float | None = None,
    wait_end: WaitEnd | None = None,
) -> list[RequestRecord]:
    """Run n_users concurrently; return records of requests sent in the measurement window.

    start_spread_s: users' first requests are spread uniformly over [0, start_spread_s]
    (default: the spec's mean think time); stationary=True replaces that by stationary_delays.
    lora: {n, dist, s} → each user session picks one adapter (see pick_adapter); None / n = 0 → base model.
    The window is [warmup_s, warmup_s + measure_s], extended until
    min_requests were sent in it or max_measure_s (default 4 × measure_s) is reached.
    If given, `stats` receives the actual window length (window_s) — throughput must be divided by it —
    the window bounds (window_start / window_end, perf_counter seconds) and every record of the level, warm-up
    and wind-down included (all_records): the answers file keeps them all, so configs share more prompts.

    Multi-process load (measure/adapters/workers.py; all three None = one process, the default):
    uids: run only these users of the n_users (user u keeps its own seed-derived stream and start delay, so
    a user behaves the same whichever process runs it); t0: the shared start (perf_counter, system-wide
    monotonic) to wait for; wait_end(in_window) → window end: replaces the local window rule (the parent
    decides it over all workers and every process uses the same bounds).
    """
    spread = mean_think_s(spec) if start_spread_s is None else start_spread_s
    cap = max_measure_s if max_measure_s is not None else 4 * measure_s
    stop = asyncio.Event()
    records: list[RequestRecord] = []
    start = time.perf_counter() if t0 is None else t0
    ids = range(n_users) if uids is None else uids
    rngs = {u: random.Random(seed * 1_000_003 + u) for u in ids}
    if stationary:  # one draw for ALL n_users (any subset reads the same delays)
        every = stationary_delays(spec, n_users, seed)
        delays = {u: every[u] for u in ids}
    else:
        delays = {u: rngs[u].uniform(0, spread) for u in ids}
    if t0 is not None:  # the other workers start at the same instant
        await asyncio.sleep(max(0.0, t0 - time.perf_counter()))
    tasks = [
        asyncio.create_task(_user(u, spec, prompts, send, rngs[u], delays[u], stop, records, lora))
        for u in ids
    ]
    window_start = start + warmup_s

    def in_window() -> int:
        return sum(1 for r in records if r.t_send >= window_start)

    if wait_end is None:
        await asyncio.sleep(warmup_s + measure_s)
        while in_window() < min_requests and time.perf_counter() - window_start < cap:
            await asyncio.sleep(0.05)
        t_end = time.perf_counter()
    else:
        t_end = await wait_end(in_window)
    stop.set()
    if stats is not None:
        stats["window_s"] = t_end - window_start
    await asyncio.gather(*tasks)
    if stats is not None:
        stats.update(window_start=window_start, window_end=t_end, all_records=list(records))
    return [r for r in records if in_measure_window(r, window_start, t_end)]


def in_measure_window(record: RequestRecord, window_start: float, window_end: float) -> bool:
    """Was the request sent inside the measurement window (the only requests the timing metrics use)?"""
    return window_start <= record.t_send < window_end

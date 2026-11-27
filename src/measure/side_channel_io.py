"""The probe loop of the prefix-cache side channel (plan l40s-box-side-channel, 43a; pure side:
measure/side_channel.py): victim then attacker probe per trial, under an optional background load.

    send = http_sender(http)                         # body → (ttft_s | None, cached tokens | -1, status)
    rows = await run_trials(send, trials, model, deadline)
    rows, load = await probe_level(base_url, trials, model, job, workers, warmup_s, probe_s)

TTFT = the response time of a /v1/completions request with max_tokens 1 (the one token IS the first token;
+ ~1 ms of HTTP). The background load is the usual load generator (measure/workers_io.run_workers) in its
own processes: the probes run alone in this event loop, so the load's client lag never delays a probe.
ETHICS: our own local engine and synthetic token ids only (see measure/side_channel.py).
"""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Awaitable, Callable, Sequence

import httpx

from measure.metrics import distribution, ttft
from measure.side_channel import Trial, completion_body, salt_verdict, salts
from measure.workers_io import run_workers

Send = Callable[[dict], Awaitable[tuple[float | None, int, str]]]


def http_sender(http: httpx.AsyncClient, timeout_s: float = 120.0) -> Send:
    async def send(body: dict) -> tuple[float | None, int, str]:
        t0 = time.perf_counter()
        try:
            resp = await http.post("/v1/completions", json=body, timeout=timeout_s)
        except (httpx.HTTPError, TimeoutError) as e:
            return None, -1, type(e).__name__
        dt = time.perf_counter() - t0
        if resp.status_code != 200:
            return None, -1, str(resp.status_code)
        usage = resp.json().get("usage") or {}
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        return dt, -1 if cached is None else int(cached), "ok"

    return send


async def run_trials(send: Send, trials: Sequence[Trial], model: str, deadline: float) -> list[dict]:
    """Each trial: the victim's secret (its salt), then the timed probe (the attacker's salt). No trial
    starts after `deadline` (perf_counter s). One row per probe; the victim's request is not a result."""
    rows = []
    for t in trials:
        if time.perf_counter() >= deadline:
            break
        victim_salt, attacker_salt = salts(t.defence)
        _, _, v_status = await send(completion_body(t.secret, victim_salt, model))
        dt, cached, status = await send(completion_body(t.probe, attacker_salt, model))
        rows.append(
            {
                "defence": t.defence,
                "prefix": t.prefix,
                "kind": t.kind,
                "order": t.index,
                "ttft_s": dt,
                "cached": cached,
                "status": status if v_status == "ok" else f"victim-{v_status}",
                "t": time.perf_counter(),
            }
        )
    return rows


async def salt_check(send: Send, model: str, seed: int, n_tokens: int = 256) -> dict:
    """The same random tokens three times: salt A (fills the cache), salt A again (must hit), salt B (must
    not). Verdict: measure.side_channel.salt_verdict."""
    rng = random.Random(seed)
    tokens = [rng.randrange(100, 150_000) for _ in range(n_tokens)]
    await send(completion_body(tokens, "check-a", model))
    _, same, s1 = await send(completion_body(tokens, "check-a", model))
    _, other, s2 = await send(completion_body(tokens, "check-b", model))
    return {
        "cached_same": same,
        "cached_other": other,
        "status": [s1, s2],
        "verdict": salt_verdict(same, other),
    }


def load_stats(records) -> dict:
    """What the background load did in its window: requests, failures, TTFT p50 / p90 (s)."""
    ok = [r for r in records if r.status == "ok" and r.token_times]
    d = distribution([ttft(r) for r in ok])
    return {
        "n": len(records),
        "failed": len(records) - len(ok),
        "ttft_p50_s": d and round(d.p50, 4),
        "ttft_p90_s": d and round(d.p90, 4),
    }


async def probe_level(
    base_url: str,
    trials: Sequence[Trial],
    model: str,
    job: dict | None,
    workers: int,
    warmup_s: float,
    probe_s: float,
    send_factory: Callable[[httpx.AsyncClient], Send] = http_sender,
) -> tuple[list[dict], dict]:
    """One load level → (probe rows, background load stats). job None = idle engine (U 0). Otherwise the
    load starts, the probes begin warmup_s after its shared start and stop at warmup_s + probe_s; when they
    finish earlier the load is stopped at once (no idle minutes). A failed load worker fails the level."""
    async with httpx.AsyncClient(base_url=base_url, timeout=None) as http:
        send = send_factory(http)
        if job is None:
            return await run_trials(send, trials, model, time.perf_counter() + probe_s), {"n": 0}
        started, stop, t0 = asyncio.Event(), asyncio.Event(), []

        def on_start(t: float) -> None:
            t0.append(t)
            started.set()

        load = asyncio.create_task(run_workers(workers, job, on_start=on_start, stop=stop))
        wait = asyncio.create_task(started.wait())
        await asyncio.wait({load, wait}, return_when=asyncio.FIRST_COMPLETED)
        if load.done():  # the load failed before it started: its error, not a hang
            wait.cancel()
            load.result()
        await asyncio.sleep(max(0.0, t0[0] + warmup_s - time.perf_counter()))
        try:
            rows = await run_trials(send, trials, model, t0[0] + warmup_s + probe_s)
        finally:
            stop.set()
        records, _ = await load
        return rows, load_stats(records)

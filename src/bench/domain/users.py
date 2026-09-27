"""Closed-loop user simulator: U users, each running multi-turn chat sessions with think time.

Each user: sample a session from the workload spec → for every turn, build a message of the planned
length, send the WHOLE conversation (real previous answers included), wait for the streamed answer,
think Z seconds, continue; when the session ends, start a new one. Only requests *sent* inside the
measurement window (after warm-up) are returned.
"""

from __future__ import annotations

import asyncio
import dataclasses
import random
import time
from collections.abc import Awaitable, Callable

from kernel.types import RequestRecord
from workloads.domain.sampler import sample_session
from workloads.domain.spec import WorkloadSpec

Send = Callable[[list[dict], int], Awaitable[tuple[RequestRecord, str]]]


async def _user(
    uid: int,
    spec: WorkloadSpec,
    prompts,
    send: Send,
    rng: random.Random,
    t_end: float,
    out: list[RequestRecord],
) -> None:
    while time.perf_counter() < t_end:
        session = sample_session(spec, rng)
        messages: list[dict] = []
        for i, turn in enumerate(session.turns):
            if time.perf_counter() >= t_end:
                return
            messages.append(
                {"role": "user", "content": prompts.message(session.class_name, turn.new_tok, rng)}
            )
            record, answer = await send(messages, turn.out_tok)
            out.append(
                dataclasses.replace(
                    record,
                    in_tok=turn.context_tok,
                    user=uid,
                    klass=session.class_name,
                    turn=i,
                    out_tok=turn.out_tok,
                )
            )
            if record.status != "ok":
                break  # a failed turn ends the session; the user starts a fresh one
            messages.append({"role": "assistant", "content": answer})
            await asyncio.sleep(turn.think_s)


async def run_users(
    n_users: int,
    spec: WorkloadSpec,
    prompts,
    send: Send,
    warmup_s: float,
    measure_s: float,
    seed: int = 0,
) -> list[RequestRecord]:
    """Run n_users concurrently for warmup_s + measure_s; return records of requests sent in the window."""
    t0 = time.perf_counter()
    t_end = t0 + warmup_s + measure_s
    records: list[RequestRecord] = []
    await asyncio.gather(
        *(
            _user(u, spec, prompts, send, random.Random(seed * 1_000_003 + u), t_end, records)
            for u in range(n_users)
        )
    )
    return [r for r in records if t0 + warmup_s <= r.t_send < t_end]

"""The closed loop of the best-case benchmark: C clients, each sends its next request right after the last
ended.

`send(messages, max_tokens, adapter)` is the load's sender (cli.run._adapter_sender → stream_chat); tests pass
a fake.
"""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import replace

from measure.domain.best_case import BestCaseSpec, level_stats
from shared.types import RequestRecord

Send = Callable[[list[dict], int, str | None], Awaitable[tuple[RequestRecord, str]]]


async def closed_loop(
    send: Send,
    prompts,
    spec: BestCaseSpec,
    concurrency: int,
    seed: int = 0,
    clock: Callable[[], float] = time.perf_counter,
) -> tuple[list[RequestRecord], float, float]:
    """Run one level; returns (every record, window_start, window_end). No new request is sent after the
    window ends; in-flight ones finish (their tokens inside the window still count)."""
    t0 = clock()
    start, end = t0 + spec.warmup_s, t0 + spec.warmup_s + spec.measure_s
    records: list[RequestRecord] = []

    async def client(i: int) -> None:
        rng = random.Random(seed * 100_003 + i)
        turn = 0
        while clock() < end:
            n_tok = rng.randint(*spec.prompt_tokens)
            messages = [{"role": "user", "content": prompts.message("chat", n_tok, rng)}]
            record, _ = await send(messages, spec.max_tokens, None)
            records.append(
                replace(record, in_tok=n_tok, user=i, klass="chat", turn=turn, out_tok=spec.max_tokens)
            )
            turn += 1

    await asyncio.gather(*(client(i) for i in range(concurrency)))
    return records, start, end


def run_level(
    send: Send, prompts, spec: BestCaseSpec, concurrency: int, seed: int = 0, clock=time.perf_counter
) -> tuple[dict, list[RequestRecord]]:
    """closed_loop + statistics: (stats row, records)."""
    records, start, end = asyncio.run(closed_loop(send, prompts, spec, concurrency, seed, clock))
    return level_stats(records, concurrency, start, end, spec.max_tokens), records

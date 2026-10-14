"""Load functions for multi-process load tests (measure/adapters/workers.py): importable by spawned workers.

`job` as users_load's, but no server: the sender answers at once after `job["answer_s"]`, no network."""

from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path

from measure.domain.users import run_users
from shared.types import RequestRecord


class WordPrompts:
    def message(self, kind, n_tok, rng):
        return f"{kind}:{n_tok}:{rng.random():.12f}"


async def instant_load(job, uids, t0, wait_end, stats):
    if job.get("pid_dir"):  # tests that signal the workers find them here
        (Path(job["pid_dir"]) / str(os.getpid())).touch()

    async def send(messages, max_tokens, adapter):
        t = time.perf_counter()
        await asyncio.sleep(job.get("answer_s", 0.0))
        return RequestRecord(t, (time.perf_counter(),), in_tok=0), f"ans{len(messages)}"

    await run_users(
        job["n_users"],
        job["spec"],
        WordPrompts(),
        send,
        **job["users_kwargs"],
        stats=stats,
        uids=uids,
        t0=t0,
        wait_end=wait_end,
    )


async def raising_load(job, uids, t0, wait_end, stats):
    if 1 in uids:
        raise RuntimeError("boom in the worker of user 1")
    await instant_load(job, uids, t0, wait_end, stats)


async def dying_load(job, uids, t0, wait_end, stats):
    if 1 in uids:
        await asyncio.sleep(0.2)
        os._exit(3)  # killed: no report at all
    await instant_load(job, uids, t0, wait_end, stats)

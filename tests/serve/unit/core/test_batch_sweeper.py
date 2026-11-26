"""The sweeper picks up batches that stopped moving: a worker died at the worst moment."""

import asyncio
import json

from batch_env import Env, req

from serve.core.batch.lifecycle import BatchStatus
from serve.core.batch.sweeper import BatchSweeper


def sweeper(e, stale_s=300.0):
    return BatchSweeper(e.store, e.worker.finalizer, e.clock, stale_s)


async def crashed_before_finalize(e, n=2):
    """Every task is counted, but the worker died before FINALIZING: the state a crash leaves."""
    b = await e.submit(*[req(f"r{i}") for i in range(n)])
    for _receipt, task, _ in await e.tasks.receive("batch-tasks", n):
        await e.blobs.put(
            f"batches/{b.id}/results/{task['task_id']}.json",
            json.dumps({"ok": True, "line": {"custom_id": task["custom_id"]}}).encode(),
        )
        await e.store.record(b.id, task["task_id"], True)
    return b


def test_a_batch_that_was_never_finalized_is_finalized_once_it_is_idle():
    e = Env()

    async def go():
        b = await crashed_before_finalize(e)
        s = sweeper(e)
        early = await s.sweep()  # a worker may still be about to finalize it
        e.clock.advance(301)
        late = await s.sweep()
        return early, late, await e.service.get("sales", b.id)

    early, late, done = e.run(go())
    assert early["finalized"] == 0 and late["finalized"] == 1
    assert done.status == BatchStatus.COMPLETED and done.output_file_id


def test_a_batch_stuck_in_finalizing_is_assembled_again():
    e = Env()

    async def go():
        b = await crashed_before_finalize(e)
        await e.store.transition(
            b.id, BatchStatus.IN_PROGRESS, BatchStatus.FINALIZING
        )  # the worker died here
        e.clock.advance(301)
        r = await sweeper(e).sweep()
        return r, await e.service.get("sales", b.id)

    r, done = e.run(go())
    assert r["recovered"] == 1 and done.status == BatchStatus.COMPLETED
    out = e.run(e.service.file_content("sales", done.output_file_id)).decode().splitlines()
    assert [json.loads(x)["custom_id"] for x in out] == ["r0", "r1"]


def test_two_sweepers_at_once_finalize_the_batch_once():
    e = Env()

    async def go():
        b = await crashed_before_finalize(e)
        e.clock.advance(301)
        a, c = await asyncio.gather(sweeper(e).sweep(), sweeper(e).sweep())
        return a["finalized"] + c["finalized"], await e.service.get("sales", b.id)

    n, done = e.run(go())
    assert n == 1 and done.status == BatchStatus.COMPLETED


def test_an_expired_batch_nobody_touches_is_expired_by_the_sweeper():
    e = Env()

    async def go():
        b = await e.submit(req("a"))
        e.clock.advance(24 * 3600 + 1)
        r = await sweeper(e).sweep()
        return r, (await e.store.get(b.id)).status

    r, status = e.run(go())
    assert r["expired"] == 1 and status == BatchStatus.EXPIRED


def test_a_lost_result_fails_the_batch_instead_of_hiding_it():
    e = Env()

    async def go():
        b = await crashed_before_finalize(e)
        del e.blobs._data[f"batches/{b.id}/results/1.json"]  # data loss behind our back
        await e.store.transition(b.id, BatchStatus.IN_PROGRESS, BatchStatus.FINALIZING)
        e.clock.advance(301)
        await sweeper(e).sweep()
        return (await e.store.get(b.id)).status

    assert e.run(go()) == BatchStatus.FAILED


def test_running_batches_and_finished_ones_are_left_alone():
    e = Env()

    async def go():
        running = await e.submit(req("a"), req("b"))  # tasks still queued: not done
        e.clock.advance(301)
        r = await sweeper(e).sweep()
        return r, (await e.store.get(running.id)).status

    r, status = e.run(go())
    assert r == {"expired": 0, "finalized": 0, "recovered": 0} and status == BatchStatus.IN_PROGRESS

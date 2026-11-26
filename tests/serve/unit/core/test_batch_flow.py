"""Create a batch, let a worker run it, read the results: all adapters in memory, the gateway scripted."""

import json
import random

import pytest
from batch_env import Env, req

from serve.core.batch.lifecycle import BatchStatus
from serve.core.batch.retry import RetryPolicy
from serve.core.errors import InvalidRequest, NotFound


def test_happy_path_completes_with_an_output_file_in_input_order():
    e = Env()

    async def go():
        b = await e.submit(req("a"), req("b"), req("c"))
        assert b.status == BatchStatus.IN_PROGRESS and b.total == 3
        await e.drain()
        done = await e.service.get("sales", b.id)
        out = (await e.service.file_content("sales", done.output_file_id)).decode().splitlines()
        return done, [json.loads(x)["custom_id"] for x in out]

    done, ids = e.run(go())
    assert done.status == BatchStatus.COMPLETED and (done.completed, done.failed) == (3, 0)
    assert ids == ["a", "b", "c"] and done.error_file_id is None
    assert all(c[0] == "sales" and c[2]["stream"] is False for c in e.gateway.calls)  # non-stream, department


def test_validation_errors_fail_the_batch_without_queueing_anything():
    e = Env()

    async def go():
        b = await e.submit(
            req("a"), "not json", req("a"), req("x", url="/v1/embeddings"), '{"custom_id": "q"}'
        )
        return b, await e.tasks.receive("batch-tasks", 10)

    b, queued = e.run(go())
    assert b.status == BatchStatus.FAILED and queued == []
    assert any("not JSON" in m for m in b.errors) and any("duplicate" in m for m in b.errors)


def test_a_permanent_error_goes_to_errors_file_and_the_batch_still_completes():
    e = Env(script=[200, 400, 200])

    async def go():
        b = await e.submit(req("a"), req("b"), req("c"))
        await e.drain()
        b = await e.service.get("sales", b.id)
        err = (await e.service.file_content("sales", b.error_file_id)).decode().splitlines()
        return b, [json.loads(x) for x in err]

    b, err = e.run(go())
    assert (b.status, b.completed, b.failed) == (BatchStatus.COMPLETED, 2, 1)
    assert err[0]["custom_id"] == "b" and err[0]["response"]["status_code"] == 400


def test_overload_is_retried_then_succeeds_and_nothing_goes_to_the_dlq():
    e = Env(script=[503, 429, 200], policy=RetryPolicy(max_attempts=4, base_s=0, cap_s=0))

    async def go():
        b = await e.submit(req("a"))
        await e.drain()
        return await e.service.get("sales", b.id)

    b = e.run(go())
    assert b.status == BatchStatus.COMPLETED and b.completed == 1 and len(e.gateway.calls) == 3
    assert e.tasks.dead == {}


def test_a_task_that_keeps_failing_is_dead_lettered_and_counted_failed():
    e = Env(script=[503] * 5, policy=RetryPolicy(max_attempts=3, base_s=0, cap_s=0))

    async def go():
        b = await e.submit(req("a"))
        await e.drain()
        return await e.service.get("sales", b.id)

    b = e.run(go())
    assert (b.status, b.failed) == (BatchStatus.COMPLETED, 1)
    [(task, reason)] = e.tasks.dead["batch-tasks"]
    assert task["custom_id"] == "a" and "3 attempts" in reason


def test_a_task_delivered_twice_is_counted_once():
    e = Env()

    async def go():
        b = await e.submit(req("a"), req("b"))
        [(r1, t1, _), (r2, t2, _)] = await e.tasks.receive("batch-tasks", 2)
        await e.worker.handle(r1, t1)
        await e.worker.handle(r1, t1)  # the same task again (visibility timeout fired before the ack)
        await e.worker.handle(r2, t2)
        return await e.service.get("sales", b.id)

    b = e.run(go())
    assert (b.status, b.completed) == (BatchStatus.COMPLETED, 2)


def test_a_task_queued_before_the_batch_is_in_progress_is_not_lost():
    e = Env()

    async def go():
        b = await e.submit(req("a"), req("b"))
        # undo the transition create() makes at the end: tasks are there, the batch is still VALIDATING
        e.store._batches[b.id] = e.store._batches[b.id].__class__(
            **{**e.store._batches[b.id].__dict__, "status": BatchStatus.VALIDATING}
        )
        await e.worker.run_once(10)  # a worker that polls early
        assert e.gateway.calls == []  # nothing ran yet, and nothing was dropped
        e.store._batches[b.id] = e.store._batches[b.id].__class__(
            **{**e.store._batches[b.id].__dict__, "status": BatchStatus.IN_PROGRESS}
        )
        e.clock.advance(5)
        await e.drain()
        return await e.service.get("sales", b.id)

    b = e.run(go())
    assert b.status == BatchStatus.COMPLETED and b.completed == 2


def test_cancel_stops_work_and_late_tasks_are_dropped():
    e = Env()

    async def go():
        b = await e.submit(req("a"), req("b"))
        c = await e.service.cancel("sales", b.id)
        await e.drain()
        return c

    c = e.run(go())
    assert c.status == BatchStatus.CANCELLED and e.gateway.calls == []


def test_a_batch_past_its_24h_window_expires_instead_of_running():
    e = Env()

    async def go():
        b = await e.submit(req("a"))
        e.clock.advance(24 * 3600 + 1)
        await e.drain()
        return await e.service.get("sales", b.id)

    assert e.run(go()).status == BatchStatus.EXPIRED and e.gateway.calls == []


def test_another_department_cannot_see_files_or_batches():
    e = Env()

    async def go():
        b = await e.submit(req("a"), owner="sales")
        with pytest.raises(NotFound):
            await e.service.get("support", b.id)
        with pytest.raises(NotFound):
            await e.service.file_content("support", b.input_file_id)
        with pytest.raises(InvalidRequest):
            await e.service.create("sales", b.input_file_id, "/v1/completions")

    e.run(go())


def test_retry_delay_is_random_within_the_policy_ceiling():
    p = RetryPolicy(max_attempts=5, base_s=2, cap_s=60)
    rng = random.Random(1)
    assert all(0 <= p.on_failure(3, 503, rng).delay_s <= 8 for _ in range(50))

"""The BatchStore port against the in-memory and the Redis adapter (fake and real)."""

import asyncio

import fakeredis
import pytest
from integration import real_redis

from adapters.memory.batches import InMemoryBatchStore
from adapters.redis_batches import RedisBatchStore
from core.batch.lifecycle import BatchStatus
from core.batch.model import Batch


@pytest.fixture(params=["memory", "redis", "real-redis"])
def store(request):
    if request.param == "memory":
        return InMemoryBatchStore()
    return RedisBatchStore(fakeredis.FakeAsyncRedis() if request.param == "redis" else real_redis())


def batch(**kw):
    base = dict(id="b1", owner="sales", input_file_id="f1", endpoint="/v1/embeddings",
                status=BatchStatus.IN_PROGRESS, created_at=1.0, expires_at=86401.0, total=3,
                metadata={"k": "v"}, errors=("x",))  # fmt: skip
    return Batch(**{**base, **kw})


def run(coro):
    return asyncio.run(coro)


def test_roundtrip(store):
    async def go():
        assert await store.get("nope") is None
        await store.put(batch())
        return await store.get("b1")

    assert run(go()) == batch()


def test_transition_is_compare_and_set(store):
    async def go():
        await store.put(batch())
        a = await store.transition("b1", BatchStatus.IN_PROGRESS, BatchStatus.FINALIZING)
        b = await store.transition(
            "b1", BatchStatus.IN_PROGRESS, BatchStatus.FINALIZING
        )  # second caller loses
        return a, b, (await store.get("b1")).status

    assert run(go()) == (True, False, BatchStatus.FINALIZING)


def test_record_counts_each_task_once(store):
    async def go():
        await store.put(batch())
        await store.record("b1", 0, True)
        await store.record("b1", 0, True)  # redelivery
        await store.record("b1", 1, False)
        return await store.record("b1", 2, True)

    b = run(go())
    assert (b.completed, b.failed, b.done) == (2, 1, True)


def test_concurrent_records_do_not_lose_counts(store):
    async def go():
        await store.put(batch(total=20))
        await asyncio.gather(*(store.record("b1", i, i % 4 != 0) for i in range(20)))
        return await store.get("b1")

    b = run(go())
    assert (b.completed, b.failed) == (15, 5)


def test_set_outputs(store):
    async def go():
        await store.put(batch())
        await store.set_outputs("b1", "file-o", None)
        return await store.get("b1")

    b = run(go())
    assert (b.output_file_id, b.error_file_id) == ("file-o", None)

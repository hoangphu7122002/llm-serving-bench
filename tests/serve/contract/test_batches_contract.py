"""The BatchStore port against the in-memory, the Redis (fake and real) and the DynamoDB (moto) adapter."""

import asyncio
import threading

import boto3
import fakeredis
import pytest
from fake_clock import FakeClock
from integration import real_redis
from moto import mock_aws

from serve.adapters.dynamo_batches import DynamoBatchStore
from serve.adapters.memory.batches import InMemoryBatchStore
from serve.adapters.redis_batches import RedisBatchStore
from serve.core.batch.lifecycle import BatchStatus
from serve.core.batch.model import Batch


@pytest.fixture
def moto_one_at_a_time(monkeypatch):
    """moto's in-process backend is not thread-safe; the store calls boto3 from worker threads at once."""
    from moto.core.botocore_stubber import BotocoreStubber  # noqa: PLC0415

    lock, call = threading.Lock(), BotocoreStubber.__call__

    def locked(self, *a, **kw):
        with lock:
            return call(self, *a, **kw)

    monkeypatch.setattr(BotocoreStubber, "__call__", locked)


@pytest.fixture(params=["memory", "redis", "real-redis", "dynamo"])
def store(request, moto_one_at_a_time):
    clock = FakeClock(1_000_000.0)
    if request.param == "dynamo":
        with mock_aws():
            db = boto3.resource("dynamodb", region_name="us-east-1")
            db.create_table(
                TableName="llmep-batches",
                KeySchema=[{"AttributeName": "pk", "KeyType": "HASH"}],
                AttributeDefinitions=[{"AttributeName": "pk", "AttributeType": "S"}],
                BillingMode="PAY_PER_REQUEST",
            )
            s = DynamoBatchStore(clock, table=db.Table("llmep-batches"))
            s.test_clock = clock
            yield s
        return
    if request.param == "memory":
        s = InMemoryBatchStore(clock)
    else:
        s = RedisBatchStore(fakeredis.FakeAsyncRedis() if request.param == "redis" else real_redis(), clock)
    s.test_clock = clock
    yield s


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

    assert run(go()) == batch(updated_at=1_000_000.0)  # the store stamps updated_at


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


def test_list_active_leaves_out_terminal_batches(store):
    async def go():
        await store.put(batch(id="a"))
        await store.put(batch(id="b"))
        await store.put(batch(id="c", status=BatchStatus.FINALIZING))
        await store.transition("b", BatchStatus.IN_PROGRESS, BatchStatus.CANCELLED)
        return sorted(x.id for x in await store.list_active())

    assert run(go()) == ["a", "c"]


def test_claim_stale_goes_to_one_caller_and_only_when_untouched(store):
    async def go():
        await store.put(batch())
        early = await store.claim_stale("b1", BatchStatus.IN_PROGRESS, 60)  # just written
        store.test_clock.advance(61)
        wrong = await store.claim_stale("b1", BatchStatus.FINALIZING, 60)  # not in that status
        first = await store.claim_stale("b1", BatchStatus.IN_PROGRESS, 60)
        second = await store.claim_stale("b1", BatchStatus.IN_PROGRESS, 60)  # claim refreshed updated_at
        store.test_clock.advance(61)
        return early, wrong, first, second, await store.claim_stale("b1", BatchStatus.IN_PROGRESS, 60)

    assert run(go()) == (False, False, True, False, True)


def test_counting_a_task_counts_as_activity(store):
    async def go():
        await store.put(batch())
        store.test_clock.advance(50)
        await store.record("b1", 0, True)
        store.test_clock.advance(50)
        return await store.claim_stale("b1", BatchStatus.IN_PROGRESS, 60)

    assert run(go()) is False

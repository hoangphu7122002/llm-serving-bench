"""The UsageStore port against the in-memory and the Redis adapter."""

import asyncio

import fakeredis
import pytest
from integration import real_redis

from adapters.memory.usage import InMemoryUsageStore
from adapters.redis_usage import RedisUsageStore


@pytest.fixture(params=["memory", "redis", "real-redis"])
def store(request):
    if request.param == "memory":
        return InMemoryUsageStore(window_s=10)
    if request.param == "redis":
        return RedisUsageStore(fakeredis.FakeAsyncRedis(), window_s=10)
    return RedisUsageStore(real_redis(), window_s=10)


def test_window_slides_and_departments_are_separate(store):
    async def go():
        await store.add("a", 1, 100)
        await store.add("a", 2, 105)
        await store.add("b", 1, 106)
        return await store.snapshot(108), await store.snapshot(112)

    first, second = asyncio.run(go())
    assert first == {"a": 3.0, "b": 1.0}
    assert second.get("a") == 2.0 and second.get("b") == 1.0

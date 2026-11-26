"""The scaler and a gateway copy share capacity through Redis (fakeredis; real: `make serve-integration`)."""

import asyncio

import fakeredis
import pytest
from fake_clock import FakeClock
from integration import real_redis

from serve.adapters.memory.scaler import InMemoryScaler
from serve.adapters.redis_admission import RedisAdmission
from serve.apps.scaler.config import ScalerConfig
from serve.apps.scaler.entrypoint import build_service

RAW = {
    "platform": "memory",
    "state": {"backend": "memory"},
    "pools": {"llm": {"min_replicas": 1, "max_replicas": 3, "max_inflight_per_replica": 8}},
}


@pytest.mark.parametrize("which", ["fake", "real"])
def test_capacity_written_by_the_scaler_is_what_a_gateway_reads(which):
    redis = fakeredis.FakeAsyncRedis() if which == "fake" else real_redis()
    clock = FakeClock(1_000_000.0)
    scaler = InMemoryScaler()
    scaler.ready["llm"] = 2
    service = build_service(ScalerConfig.from_dict(RAW), RedisAdmission(redis, clock), scaler)
    gateway_side = RedisAdmission(redis, clock)  # a second client of the same state, as a gateway copy

    async def go():
        await service.reconcile()
        return (await gateway_side.stats("llm")).capacity

    assert asyncio.run(go()) == 16

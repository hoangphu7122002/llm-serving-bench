"""The use case end to end with in-memory adapters (no network, no web framework)."""

import asyncio

from serve.adapters.fake_upstream import FakeUpstream
from serve.adapters.memory.admission import InMemoryAdmission
from serve.adapters.memory.keys import InMemoryKeyStore
from serve.adapters.memory.telemetry import InMemoryTelemetry
from serve.adapters.memory.usage import InMemoryUsageStore
from serve.adapters.system_clock import SystemClock
from serve.core.admission.ticket import Priority
from serve.core.gateway.frames import Data, Failed, Rejected, Status
from serve.core.gateway.service import GatewayService
from serve.core.gateway.settings import GatewaySettings
from serve.core.identity.principal import Principal
from serve.core.routing.route import ModelRoute

BODY = {"model": "llm", "stream": True, "max_tokens": 3, "messages": [{"role": "user", "content": "hi"}]}


def make(capacity=4, upstream=None, **settings):
    clock = SystemClock()
    keys = {
        "k-sales": Principal("sale", "sales", 1.0, status_frames=True),
        "k-quiet": Principal("quie", "support", 1.0),
    }
    s = GatewaySettings(
        routes={"llm": ModelRoute("llm", "short", "long")},
        weights={"sales": 1.0, "support": 1.0},
        **{"queue_timeout_s": 0.3, "status_after_s": 0.05, **settings},
    )
    adm = InMemoryAdmission(clock, {"short": capacity, "long": capacity})
    tel = InMemoryTelemetry()
    svc = GatewayService(
        keys=InMemoryKeyStore(keys), usage=InMemoryUsageStore(), admission=adm,
        upstream=upstream or FakeUpstream(ttft_s=0.01, tpot_s=0.001), telemetry=tel, clock=clock, settings=s,
    )  # fmt: skip
    return svc, adm, tel


async def collect(svc, key="k-sales", body=BODY, **kw):
    return [f async for f in svc.handle(key, "/v1/chat/completions", body, **kw)]


def test_happy_path_streams_and_records_ttft_and_tpot():
    svc, adm, tel = make()
    frames = asyncio.run(collect(svc))
    assert all(isinstance(f, Data) for f in frames) and len(frames) == 4  # 3 tokens + [DONE]
    rec = tel.records[0]
    assert rec.status == 200 and rec.pool == "short" and rec.ttft_s >= 0.01 and rec.tpot_s is not None
    assert adm.ledger("short").in_flight == 0  # the slot came back


def test_bad_key_unknown_model_and_rate_limit():
    svc, _, _ = make(rate_capacity=2)
    assert asyncio.run(collect(svc, key="nope")) == [Rejected(401, "invalid api key")]
    unknown = asyncio.run(collect(svc, body={**BODY, "model": "zzz"}))
    assert isinstance(unknown[0], Rejected) and unknown[0].status == 404
    asyncio.run(collect(svc))
    asyncio.run(collect(svc))
    limited = asyncio.run(collect(svc))
    assert isinstance(limited[0], Rejected) and limited[0].status == 429 and limited[0].retry_after_s


def test_full_pool_waits_then_503_with_retry_after_when_the_client_gets_no_status_frames():
    svc, _, tel = make(capacity=0)
    frames = asyncio.run(collect(svc, key="k-quiet"))
    assert len(frames) == 1 and isinstance(frames[0], Rejected) and frames[0].status == 503
    assert frames[0].retry_after_s and tel.records[0].status == 503


def test_pool_at_zero_waits_for_the_cold_start_instead_of_503():
    async def go():
        svc, adm, _ = make(capacity=0, cold_start_timeout_s=3.0)  # T is 0.3 s: the cold start outlasts it
        task = asyncio.create_task(collect(svc, key="k-quiet"))
        await asyncio.sleep(0.6)  # past T
        await adm.set_capacity("short", 1)  # the replica came up
        return await task

    frames = asyncio.run(go())
    assert not any(isinstance(f, Rejected) for f in frames) and isinstance(frames[-1], Data)


def test_cold_start_wait_ends_in_503_when_no_replica_comes():
    svc, _, _ = make(capacity=0, cold_start_timeout_s=0.5)
    frames = asyncio.run(collect(svc, key="k-quiet"))
    assert isinstance(frames[0], Rejected) and frames[0].status == 503


def test_opted_in_client_sees_queued_then_running_when_a_slot_frees():
    async def go():
        svc, adm, _ = make(capacity=0, queue_timeout_s=3.0)
        task = asyncio.create_task(collect(svc))
        await asyncio.sleep(0.15)
        await adm.set_capacity("short", 1)
        return await task

    frames = asyncio.run(go())
    assert frames[0] == Status("queued") and Status("running") in frames
    assert isinstance(frames[-1], Data)


def test_opted_in_client_gets_an_in_stream_failure_when_the_wait_ends_after_status_frames():
    svc, _, _ = make(capacity=0)
    frames = asyncio.run(collect(svc))
    assert frames[0] == Status("queued") and isinstance(frames[-1], Failed)


def test_chat_is_served_before_batch_when_a_slot_frees():
    async def go():
        svc, adm, _ = make(capacity=0, queue_timeout_s=3.0)
        order = []

        async def run(name, prio):
            await collect(svc, key="k-quiet", priority=prio)
            order.append(name)

        t1 = asyncio.create_task(run("batch", Priority.BATCH))
        await asyncio.sleep(0.05)
        t2 = asyncio.create_task(run("chat", Priority.CHAT))
        await asyncio.sleep(0.05)
        await adm.set_capacity("short", 1)
        await asyncio.gather(t1, t2)
        return order

    assert asyncio.run(go()) == ["chat", "batch"]


def test_pool_failure_before_the_first_byte_is_retried_then_502():
    up = FakeUpstream(fail_pools={"short"})
    svc, adm, _ = make(upstream=up)
    frames = asyncio.run(collect(svc))
    assert isinstance(frames[0], Rejected) and frames[0].status == 502
    assert len(up.calls) == 2  # one try + one retry
    assert adm.ledger("short").in_flight == 0


def test_full_replica_429_or_503_is_retried_then_502_never_a_client_429():
    for status in (429, 503):
        up = FakeUpstream(fail_pools={"short"}, fail_status=status)
        svc, adm, _ = make(upstream=up)
        frames = asyncio.run(collect(svc))
        assert (
            isinstance(frames[0], Rejected) and frames[0].status == 502
        )  # never 429: that is our own limiter
        assert len(up.calls) == 2, status  # one try + one retry
        assert adm.ledger("short").in_flight == 0


def test_client_error_from_the_pool_is_not_retried():
    up = FakeUpstream(fail_pools={"short"}, fail_status=400)
    svc, _, _ = make(upstream=up)
    frames = asyncio.run(collect(svc))
    assert isinstance(frames[0], Rejected) and frames[0].status == 502
    assert len(up.calls) == 1


def test_own_rate_limit_429_makes_no_upstream_call():
    up = FakeUpstream()
    svc, _, _ = make(upstream=up, rate_capacity=1)
    asyncio.run(collect(svc))
    calls = len(up.calls)
    limited = asyncio.run(collect(svc))
    assert isinstance(limited[0], Rejected) and limited[0].status == 429
    assert len(up.calls) == calls


def test_client_disconnect_gives_the_slot_back():
    async def go():
        svc, adm, _ = make()
        gen = svc.handle("k-sales", "/v1/chat/completions", BODY)
        await anext(gen)
        assert adm.ledger("short").in_flight == 1
        await gen.aclose()  # what the web server does when the client leaves
        return adm.ledger("short").in_flight

    assert asyncio.run(go()) == 0

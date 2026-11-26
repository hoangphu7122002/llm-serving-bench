"""The Admission port, specified once and run against every adapter. The cases are those of
core/admission/ledger.py: an adapter that passes them grants slots exactly like the SlotLedger."""

import asyncio

import fakeredis
import pytest
from fake_clock import FakeClock
from integration import real_redis

from serve.adapters.memory.admission import InMemoryAdmission
from serve.adapters.redis_admission import RedisAdmission
from serve.core.admission.ticket import Priority, Ticket


@pytest.fixture(params=["memory", "redis", "real-redis"])
def env(request):
    clock = FakeClock(1_000_000.0)
    if request.param == "memory":
        return InMemoryAdmission(clock, lease_ttl_s=10), clock
    if request.param == "redis":
        return RedisAdmission(fakeredis.FakeAsyncRedis(), clock, lease_ttl_s=10), clock
    return RedisAdmission(real_redis(), clock, lease_ttl_s=10), clock


def ticket(clock, i, pool="p", prio=Priority.CHAT, deadline_s=30.0, at=None):
    at = clock.now() if at is None else at
    return Ticket(str(i), pool, prio, "dept", at, at + deadline_s)


def run(coro):
    return asyncio.run(coro)


def test_grants_up_to_capacity_then_queues(env):
    adm, clock = env

    async def go():
        await adm.set_capacity("p", 2)
        got = [await adm.acquire(ticket(clock, i)) for i in (1, 2, 3)]
        return got, await adm.stats("p")

    got, st = run(go())
    assert got == [True, True, False]
    assert (st.in_flight, st.capacity, st.depth) == (2, 2, 1)


def test_release_wakes_the_next_ticket_chat_before_batch_then_arrival_order(env):
    adm, clock = env

    async def go():
        await adm.set_capacity("p", 1)
        t0 = ticket(clock, "holder")
        assert await adm.acquire(t0)
        waiting = {
            "batch": ticket(clock, "batch", prio=Priority.BATCH, at=clock.now() + 1),
            "chat-late": ticket(clock, "chat-late", at=clock.now() + 3),
            "chat-early": ticket(clock, "chat-early", at=clock.now() + 2),
        }
        for t in waiting.values():
            assert not await adm.acquire(t)
        order = []
        for name in ("holder", "chat-early", "chat-late"):
            released = t0 if name == "holder" else waiting[name]
            await adm.release(released)
            for n, t in waiting.items():
                if n not in order and await adm.wait(t, 0.05):
                    order.append(n)
                    break
        return order

    assert run(go()) == ["chat-early", "chat-late", "batch"]


def test_a_waiting_ticket_past_its_deadline_leaves_the_queue(env):
    adm, clock = env

    async def go():
        await adm.set_capacity("p", 0)
        await adm.acquire(ticket(clock, 1, deadline_s=30))
        clock.advance(31)
        return await adm.stats("p")

    assert run(go()).depth == 0


def test_the_lease_of_a_vanished_holder_is_taken_back_and_renew_prevents_it(env):
    adm, clock = env

    async def go():
        await adm.set_capacity("p", 1)
        a, b = ticket(clock, "a"), ticket(clock, "b")
        assert await adm.acquire(a)
        clock.advance(8)
        await adm.renew(a)
        clock.advance(8)  # 16 s after the grant but 8 s after the renewal: still held
        assert (await adm.stats("p")).in_flight == 1
        clock.advance(3)  # 11 s after the renewal: the lease lapsed
        assert await adm.acquire(b)  # the slot is free again
        return await adm.stats("p")

    assert run(go()).in_flight == 1


def test_cancel_removes_a_waiting_ticket_without_a_ghost_grant(env):
    adm, clock = env

    async def go():
        await adm.set_capacity("p", 1)
        a, b = ticket(clock, "a"), ticket(clock, "b")
        await adm.acquire(a)
        await adm.acquire(b)
        await adm.cancel(b)
        await adm.release(a)
        return await adm.stats("p")

    st = run(go())
    assert (st.in_flight, st.depth) == (0, 0)


def test_capacity_up_grants_waiters_and_capacity_down_never_evicts(env):
    adm, clock = env

    async def go():
        await adm.set_capacity("p", 0)
        ts = [ticket(clock, i) for i in (1, 2, 3)]
        for t in ts:
            await adm.acquire(t)
        await adm.set_capacity("p", 2)
        assert (await adm.stats("p")).in_flight == 2
        await adm.set_capacity("p", 1)
        assert (await adm.stats("p")).in_flight == 2  # leases are kept
        await adm.release(ts[0])
        assert (await adm.stats("p")).in_flight == 1  # in_flight 1 = capacity 1: nobody new yet
        assert (await adm.stats("p")).depth == 1

    run(go())


def test_wait_times_out_when_nothing_is_released(env):
    adm, clock = env

    async def go():
        await adm.set_capacity("p", 0)
        t = ticket(clock, 1)
        await adm.acquire(t)
        return await adm.wait(t, 0.05)

    assert run(go()) is False


def test_oldest_wait_is_reported(env):
    adm, clock = env

    async def go():
        await adm.set_capacity("p", 0)
        await adm.acquire(ticket(clock, 1))
        clock.advance(7)
        return await adm.stats("p")

    assert run(go()).oldest_wait_s == pytest.approx(7, abs=0.01)

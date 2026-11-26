"""DynamoAdmission against moto: the slot cases of the Admission contract (grant up to capacity, lease lapse
and renew, release, capacity down never evicts) plus what is specific to the no-queue variant (batch
reserve, bounded wait, no over-grant under concurrency). The queue cases of test_admission_contract.py
do not apply."""

import asyncio

import boto3
import pytest
from fake_clock import FakeClock
from moto import mock_aws

from serve.adapters.dynamo_admission import DynamoAdmission
from serve.core.admission.ticket import Priority, Ticket


@pytest.fixture
def env():
    with mock_aws():
        db = boto3.resource("dynamodb", region_name="us-east-1")
        db.create_table(
            TableName="llmep-admission",
            KeySchema=[{"AttributeName": "pk", "KeyType": "HASH"}],
            AttributeDefinitions=[{"AttributeName": "pk", "AttributeType": "S"}],
            BillingMode="PAY_PER_REQUEST",
        )
        clock = FakeClock(1_000_000.0)

        def make(**kw):
            return DynamoAdmission(
                clock, table=db.Table("llmep-admission"), lease_ttl_s=10, poll_s=0.01, **kw
            )

        yield make, clock


def ticket(clock, i, prio=Priority.CHAT):
    return Ticket(str(i), "p", prio, "dept", clock.now(), clock.now() + 30)


def run(coro):
    return asyncio.run(coro)


def test_grants_up_to_capacity_then_says_no(env):
    make, clock = env
    adm = make()

    async def go():
        await adm.set_capacity("p", 2)
        got = [await adm.acquire(ticket(clock, i)) for i in (1, 2, 3)]
        return got, await adm.stats("p")

    got, st = run(go())
    assert got == [True, True, False]
    assert (st.in_flight, st.capacity, st.depth) == (2, 2, 0)


def test_acquire_twice_with_the_same_ticket_holds_one_slot(env):
    make, clock = env
    adm = make()

    async def go():
        await adm.set_capacity("p", 2)
        t = ticket(clock, "a")
        assert await adm.acquire(t) and await adm.acquire(t)
        return await adm.stats("p")

    assert run(go()).in_flight == 1


def test_release_frees_a_slot(env):
    make, clock = env
    adm = make()

    async def go():
        await adm.set_capacity("p", 1)
        a, b = ticket(clock, "a"), ticket(clock, "b")
        assert await adm.acquire(a) and not await adm.acquire(b)
        await adm.release(a)
        return await adm.acquire(b)

    assert run(go())


def test_the_lease_of_a_vanished_holder_is_taken_back_and_renew_prevents_it(env):
    make, clock = env
    adm = make()

    async def go():
        await adm.set_capacity("p", 1)
        a, b = ticket(clock, "a"), ticket(clock, "b")
        assert await adm.acquire(a)
        clock.advance(8)
        await adm.renew(a)
        clock.advance(8)  # 16 s after the grant but 8 s after the renewal: still held
        assert (await adm.stats("p")).in_flight == 1
        clock.advance(3)  # 11 s after the renewal: the lease lapsed
        assert await adm.acquire(b)
        return await adm.stats("p")

    assert run(go()).in_flight == 1


def test_capacity_down_never_evicts(env):
    make, clock = env
    adm = make()

    async def go():
        await adm.set_capacity("p", 3)
        for i in (1, 2, 3):
            assert await adm.acquire(ticket(clock, i))
        await adm.set_capacity("p", 1)
        st = await adm.stats("p")
        assert not await adm.acquire(ticket(clock, 4))
        return st

    st = run(go())
    assert (st.in_flight, st.capacity) == (3, 1)


def test_batch_needs_a_slot_beyond_the_reserve_chat_does_not(env):
    make, clock = env
    adm = make(batch_reserve=1)

    async def go():
        await adm.set_capacity("p", 2)
        assert await adm.acquire(ticket(clock, "b1", Priority.BATCH))  # 1 of 2: leaves the reserve free
        assert not await adm.acquire(ticket(clock, "b2", Priority.BATCH))
        return await adm.acquire(ticket(clock, "c1"))  # chat takes the reserved slot

    assert run(go())


def test_wait_is_granted_when_a_slot_frees_and_times_out_otherwise(env):
    make, clock = env
    adm = make()

    async def go():
        await adm.set_capacity("p", 1)
        a, b = ticket(clock, "a"), ticket(clock, "b")
        assert await adm.acquire(a) and not await adm.acquire(b)
        assert not await adm.wait(b, 0.05)  # nothing released
        freer = asyncio.create_task(_release_soon(adm, a))
        granted = await adm.wait(b, 2.0)
        await freer
        return granted

    assert run(go())


async def _release_soon(adm, t):
    await asyncio.sleep(0.05)
    await adm.release(t)


def test_concurrent_copies_never_grant_more_than_capacity(env):
    make, clock = env
    copies = [make() for _ in range(4)]  # four gateway copies, one table

    async def go():
        await copies[0].set_capacity("p", 5)
        got = await asyncio.gather(*(copies[i % 4].acquire(ticket(clock, i)) for i in range(20)))
        return sum(got), (await copies[0].stats("p")).in_flight

    granted, in_flight = run(go())
    assert (granted, in_flight) == (5, 5)


def test_refusals_are_counted_per_window_even_with_capacity_zero(env):
    make, clock = env
    adm = make()

    async def go():
        assert not await adm.acquire(ticket(clock, "a"))  # no capacity at all: a pool at 0 replicas
        assert not await adm.acquire(ticket(clock, "b"))
        assert await adm.refused_since("p", 60) == 2
        clock.advance(600)
        assert not await adm.acquire(ticket(clock, "c"))
        return await adm.refused_since("p", 60), await adm.refused_since("p", 900)

    assert run(go()) == (1, 3)

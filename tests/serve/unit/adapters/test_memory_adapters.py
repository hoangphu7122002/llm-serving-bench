import asyncio

from fake_clock import FakeClock

from serve.adapters.memory.admission import InMemoryAdmission
from serve.adapters.memory.scaler import InMemoryScaler
from serve.adapters.memory.usage import InMemoryUsageStore
from serve.core.admission.ticket import Priority, Ticket


def test_usage_window_slides():
    async def go():
        u = InMemoryUsageStore(window_s=10)
        await u.add("a", 1, 0)
        await u.add("a", 2, 5)
        await u.add("b", 1, 6)
        return await u.snapshot(8), await u.snapshot(12)

    assert asyncio.run(go()) == ({"a": 3, "b": 1}, {"a": 2, "b": 1})


def test_admission_wakes_a_waiter_on_release_and_times_out_otherwise():
    clock = FakeClock()
    a = InMemoryAdmission(clock, {"p": 1})
    t1 = Ticket("1", "p", Priority.CHAT, "d", clock.now(), clock.now() + 30)
    t2 = Ticket("2", "p", Priority.CHAT, "d", clock.now(), clock.now() + 30)

    async def go():
        assert await a.acquire(t1) and not await a.acquire(t2)
        assert await a.wait(t2, 0.05) is False  # nobody released yet
        waiter = asyncio.create_task(a.wait(t2, 1.0))
        await asyncio.sleep(0.01)
        await a.release(t1)
        return await waiter

    assert asyncio.run(go()) is True


def test_scaler_remembers():
    s = InMemoryScaler()

    async def go():
        await s.set_replicas("p", 3)
        s.ready["p"] = 2
        return s.target["p"], await s.ready_replicas("p")

    assert asyncio.run(go()) == (3, 2)

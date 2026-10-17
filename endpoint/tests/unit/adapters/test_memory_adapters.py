import asyncio

from fake_clock import FakeClock

from adapters.memory.admission import InMemoryAdmission
from adapters.memory.scaler import InMemoryScaler
from adapters.memory.tasks import InMemoryTaskQueue
from adapters.memory.usage import InMemoryUsageStore
from core.admission.ticket import Priority, Ticket


def test_usage_window_slides():
    u = InMemoryUsageStore(window_s=10)
    u.add("a", 1, 0)
    u.add("a", 2, 5)
    u.add("b", 1, 6)
    assert u.snapshot(8) == {"a": 3, "b": 1}
    assert u.snapshot(12) == {"a": 2, "b": 1}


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


def test_task_queue_redelivers_with_a_higher_count_and_dead_letters():
    q = InMemoryTaskQueue()

    async def go():
        await q.send("jobs", {"n": 1})
        ((r1, task, c1),) = await q.receive("jobs")
        await q.redeliver("jobs")  # the worker died: the visibility timeout passed
        ((r2, _, c2),) = await q.receive("jobs")
        await q.dead_letter("jobs", r2, "too many tries")
        return c1, c2, q.dead["jobs"]

    c1, c2, dead = asyncio.run(go())
    assert (c1, c2) == (1, 2) and dead == [({"n": 1}, "too many tries")]


def test_scaler_remembers():
    s = InMemoryScaler()

    async def go():
        await s.set_replicas("p", 3)
        s.ready["p"] = 2
        return s.target["p"], await s.ready_replicas("p")

    assert asyncio.run(go()) == (3, 2)

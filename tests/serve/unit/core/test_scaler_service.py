import asyncio
from datetime import datetime
from zoneinfo import ZoneInfo

from fake_clock import FakeClock

from serve.adapters.memory.admission import InMemoryAdmission
from serve.adapters.memory.scaler import InMemoryScaler
from serve.core.admission.ticket import Priority, Ticket
from serve.core.scaling.policy import ScalingPolicy
from serve.core.scaling.rules import ScaleRules
from serve.core.scaling.schedule import WarmSchedule, WarmWindow
from serve.core.scaling.service import ScalerService, ScalerSettings

RULES = ScaleRules(min_replicas=1, max_replicas=4, max_inflight_per_replica=10)


def make(schedule=None, ready=1):
    clock = FakeClock(1_000_000.0)
    adm, scaler = InMemoryAdmission(clock), InMemoryScaler()
    scaler.ready["p"] = ready
    svc = ScalerService({"p": ScalingPolicy(RULES)}, scaler, adm, clock, schedule, ScalerSettings())
    return svc, adm, scaler, clock


def run(coro):
    return asyncio.run(coro)


def fill(adm, clock, n):
    """n tickets in flight."""

    async def go():
        for i in range(n):
            await adm.acquire(Ticket(str(i), "p", Priority.CHAT, "d", clock.now(), clock.now() + 30))

    run(go())


def test_overload_adds_one_replica_and_a_repeat_does_nothing():
    svc, adm, scaler, clock = make()
    run(adm.set_capacity("p", 10))
    fill(adm, clock, 9)

    async def go():
        a = await svc.handle("p", "overload")
        b = await svc.handle("p", "overload")  # Alertmanager repeats the alert
        return a, b

    a, b = run(go())
    assert (a.previous, a.target, a.applied) == (1, 2, True)
    assert (b.target, b.applied, b.reason) == (2, False, "a replica is still starting")
    assert scaler.target == {"p": 2}


def test_cooldown_blocks_a_second_step_up_until_it_passes():
    svc, adm, scaler, clock = make(ready=1)
    run(adm.set_capacity("p", 10))
    fill(adm, clock, 9)
    run(svc.handle("p", "overload"))
    scaler.ready["p"] = 2  # the new replica answers
    run(adm.set_capacity("p", 20))
    fill(adm, clock, 15)  # leases of the first tickets overlap: same ids, so 15 in flight in all
    o = run(svc.handle("p", "overload"))
    assert (o.target, o.reason) == (2, "cooldown")
    clock.advance(121)  # the leases lapsed too: load is still there, so the holders renew / come again
    fill(adm, clock, 15)
    assert run(svc.handle("p", "overload")).target == 3


def test_idle_scales_down_only_when_quiet_long_enough_and_after_cooldown():
    svc, adm, scaler, clock = make(ready=3)
    run(adm.set_capacity("p", 30))
    run(svc.reconcile())  # first look: quiet clock starts
    clock.advance(300)
    assert run(svc.handle("p", "idle")).reason == "not quiet long enough"
    clock.advance(400)
    o = run(svc.handle("p", "idle"))
    assert (o.previous, o.target, o.applied) == (3, 2, True)
    assert run(adm.stats("p")).capacity == 20  # slots taken away before the replica goes
    assert run(svc.handle("p", "idle")).reason == "cooldown"


def test_reconcile_makes_capacity_follow_ready_replicas_not_the_target():
    svc, adm, scaler, clock = make(ready=1)
    run(svc.reconcile())
    assert run(adm.stats("p")).capacity == 10
    scaler.ready["p"] = 3
    run(svc.reconcile())
    assert run(adm.stats("p")).capacity == 30


def test_schedule_warms_before_the_peak_and_is_a_floor_for_idle():
    tz = ZoneInfo("Asia/Ho_Chi_Minh")
    peak = datetime(2026, 10, 19, 9, 0, tzinfo=tz).timestamp()  # a Monday
    window = WarmWindow("p", 3, ("mon",), "08:30", "18:00", "Asia/Ho_Chi_Minh")
    svc, adm, scaler, clock = make(WarmSchedule([window]), ready=1)
    clock.t = peak - 24 * 3600  # Sunday: no floor, the first look sets the minimum
    run(svc.reconcile())
    assert scaler.target == {"p": 1}
    clock.t = peak
    out = run(svc.reconcile())
    assert [(o.signal, o.target) for o in out] == [("schedule", 3)]
    assert scaler.target == {"p": 3}
    scaler.ready["p"] = 3
    clock.advance(5000)
    assert run(svc.handle("p", "idle")).target == 3  # not below the floor
    clock.t = datetime(2026, 10, 19, 19, 0, tzinfo=tz).timestamp()  # after hours: no floor
    assert WarmSchedule([window]).floor("p", clock.t) == 0
    assert (
        WarmSchedule([window]).floor("p", datetime(2026, 10, 20, 9, 0, tzinfo=tz).timestamp()) == 0
    )  # Tuesday


def test_first_reconcile_tells_the_platform_the_minimum():
    svc, adm, scaler, clock = make(ready=0)
    run(svc.reconcile())
    assert scaler.target == {"p": 1}  # min_replicas
    run(svc.reconcile())  # only once
    assert svc.history == []


def test_reconcile_tells_the_platform_the_target_again_when_it_forgot():
    svc, adm, scaler, clock = make(ready=0)
    run(svc.reconcile())  # first look: target 1
    scaler.target.clear()  # the pool app was redeployed: min_containers is back to 0
    run(svc.reconcile())
    assert scaler.target == {}  # too soon, a replica may still be starting
    clock.advance(61)
    run(svc.reconcile())
    assert scaler.target == {"p": 1}
    scaler.target.clear()
    scaler.ready["p"] = 1  # a replica answers: nothing to repeat
    clock.advance(61)
    run(svc.reconcile())
    assert scaler.target == {}

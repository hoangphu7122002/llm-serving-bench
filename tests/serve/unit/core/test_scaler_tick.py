"""ScalerService.tick(): the alerts the scheduled scaler raises itself; state that survives a new process."""

import asyncio

from fake_clock import FakeClock

from serve.adapters.memory.admission import InMemoryAdmission
from serve.adapters.memory.scaler import InMemoryScaler
from serve.core.admission.ticket import Priority, Ticket
from serve.core.scaling.policy import ScalingPolicy
from serve.core.scaling.rules import ScaleRules
from serve.core.scaling.service import ScalerService, ScalerSettings
from serve.core.scaling.state import RamScalerState

RULES = ScaleRules(min_replicas=0, max_replicas=4, max_inflight_per_replica=10)


def make(ready=1, state=None, refusals=None):
    clock = FakeClock(1_000_000.0)
    adm, scaler = InMemoryAdmission(clock), InMemoryScaler()
    scaler.ready["p"] = ready
    state = state or RamScalerState()

    def service():
        return ScalerService({"p": ScalingPolicy(RULES)}, scaler, adm, clock, None, ScalerSettings(), state)

    async def refused(pool, window_s):
        return refusals.get("n", 0) if refusals is not None else 0

    return service, adm, scaler, clock, refused


def run(coro):
    return asyncio.run(coro)


def fill(adm, clock, n):
    async def go():
        for i in range(n):
            await adm.acquire(Ticket(str(i), "p", Priority.CHAT, "d", clock.now(), clock.now() + 600))

    run(go())


def test_a_refusal_at_zero_replicas_starts_one():
    refusals = {"n": 3}
    service, adm, scaler, clock, refused = make(ready=0, refusals=refusals)
    svc = service()

    async def go():
        return await svc.tick(refused)

    outcomes = run(go())
    assert scaler.target["p"] == 1 and [o.reason for o in outcomes if o.applied] == ["overload"]


def test_load_must_last_overload_for_s_before_it_counts():
    service, adm, scaler, clock, refused = make(ready=1)
    svc = service()
    run(adm.set_capacity("p", 10))
    fill(adm, clock, 9)

    async def look():
        return [o for o in await svc.tick(refused) if o.signal == "overload"]

    assert run(look()) == []  # first look: overloaded for 0 s
    clock.advance(30)
    assert run(look()) == []
    clock.advance(31)
    (o,) = run(look())
    assert (o.applied, o.target) == (True, 2)


def test_load_that_goes_away_resets_the_hysteresis():
    service, adm, scaler, clock, refused = make(ready=1)
    svc = service()
    run(adm.set_capacity("p", 10))
    fill(adm, clock, 9)
    run(svc.tick(refused))
    clock.advance(50)
    for i in range(9):
        run(adm.release(Ticket(str(i), "p", Priority.CHAT, "d", 0, 0)))
    run(svc.tick(refused))  # quiet look: the clock of the overload starts again
    fill(adm, clock, 9)
    clock.advance(30)
    assert [o for o in run(svc.tick(refused)) if o.signal == "overload"] == []


def test_idle_traffic_scales_down_only_after_the_quiet_time():
    service, adm, scaler, clock, refused = make(ready=2)
    svc = service()
    run(adm.set_capacity("p", 20))
    run(svc.tick(refused))
    clock.advance(RULES.down_quiet_s - 1)
    assert not any(o.applied for o in run(svc.tick(refused)))
    clock.advance(2)
    out = [o for o in run(svc.tick(refused)) if o.applied]
    assert [(o.signal, o.target) for o in out] == [("idle", 1)]


def test_state_survives_a_new_service_so_the_cooldown_still_holds():
    state = RamScalerState()
    refusals = {"n": 1}
    service, adm, scaler, clock, refused = make(ready=0, state=state, refusals=refusals)
    run(service().tick(refused))  # first process: 0 -> 1
    assert scaler.target["p"] == 1
    scaler.ready["p"] = 1
    refusals["n"] = 5
    clock.advance(10)  # a second process (new service object, same stored state): inside the cooldown
    out = run(service().tick(refused))
    assert not any(o.applied for o in out) and scaler.target["p"] == 1


def test_a_platform_error_does_not_stop_the_tick_and_the_next_tick_retries():
    service, adm, scaler, clock, refused = make(ready=0, refusals={"n": 1})
    svc = service()
    calls = {"n": 0}
    real = scaler.ready_replicas

    async def flaky(pool):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise RuntimeError("modal unavailable")
        return await real(pool)

    scaler.ready_replicas = flaky
    assert run(svc.tick(refused)) == [] and "p" not in scaler.target  # nothing applied, nothing raised
    out = run(svc.tick(refused))
    assert scaler.target["p"] == 1 and any(o.applied for o in out)

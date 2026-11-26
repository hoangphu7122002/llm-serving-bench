"""The scaler: turns alerts and a periodic check into replica counts and dispatcher capacity.

Three entry points:
  handle(pool, signal)  an alert fired ('overload' / 'idle'): decide, respect cooldowns, call the platform.
  reconcile()           every few seconds: capacity follows the replicas that really answer, and the warm
                        schedule raises the floor before a peak.
  tick()                one scheduled look (no Prometheus / Alertmanager): reconcile, then raise the alerts
                        itself from the slot ledger (load for `overload_for_s`, refusals at once, idle) and
                        handle them. What it remembers between looks lives in a ScalerStateStore.
Idempotent: the same alert twice asks the platform for the same count once. Down is slower than up.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace

from serve.core.ports.admission import Admission
from serve.core.ports.clock import Clock
from serve.core.ports.scaler import Scaler
from serve.core.ports.scaler_state import ScalerStateStore
from serve.core.scaling.policy import ScalingPolicy
from serve.core.scaling.rules import PoolState
from serve.core.scaling.schedule import WarmSchedule
from serve.core.scaling.state import RamScalerState

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ScalerSettings:
    cooldown_up_s: float = 120.0  # after any change, no further step up for this long
    cooldown_down_s: float = 600.0  # after any change, no step down for this long
    busy_fraction: float = 0.3  # in-flight / capacity above this (or a queue) counts as busy
    overload_for_s: float = 60.0  # tick(): in-flight above the rule's load fraction for this long = overload
    idle_fraction: float = 0.1  # tick(): in-flight below this share of capacity = idle (the policy waits)
    reassert_s: float = (
        60.0  # reconcile(): ready below target, tell the platform the target again at most this often
    )
    refused_window_s: float = 60.0  # tick(): refusals counted over at most this long (since the last change)


@dataclass(frozen=True)
class Outcome:
    pool: str
    signal: str
    previous: int
    target: int
    reason: str
    applied: bool  # the platform was called


class ScalerService:
    def __init__(
        self,
        policies: dict[str, ScalingPolicy],
        scaler: Scaler,
        admission: Admission,
        clock: Clock,
        schedule: WarmSchedule | None = None,
        settings: ScalerSettings | None = None,
        state: ScalerStateStore | None = None,
    ):
        self.policies, self.scaler, self.admission, self.clock = policies, scaler, admission, clock
        self.schedule = schedule or WarmSchedule()
        self.settings = settings or ScalerSettings()
        self.state = state or RamScalerState()
        self._lock = asyncio.Lock()
        self.history: list[Outcome] = []

    def pools(self) -> list[str]:
        return list(self.policies)

    async def handle(self, pool: str, signal: str, refused: int = 0) -> Outcome:
        if pool not in self.policies:
            raise KeyError(pool)
        async with self._lock:
            mem = await self.state.load(pool)
            state = replace(await self._observe(pool, mem), refused=refused)
            now = self.clock.now()
            cur = state.replicas_target
            decision = self.policies[pool].decide(state, signal)
            target = max(decision.target, self.schedule.floor(pool, now))
            reason = decision.reason
            since = now - mem.get("changed_at", float("-inf"))
            if target > cur and since < self.settings.cooldown_up_s:
                target, reason = cur, "cooldown"
            elif target < cur and since < self.settings.cooldown_down_s:
                target, reason = cur, "cooldown"
            outcome = await self._apply(pool, signal, state, target, reason, mem)
            await self.state.save(pool, mem)
            return outcome

    async def reconcile(self) -> list[Outcome]:
        """Capacity = ready replicas x slots each; warm floor from the schedule. The first call also tells the
        platform the starting count (at least `min_replicas`), so the scaler owns the minimum."""
        out = []
        async with self._lock:
            for pool in self.policies:
                mem = await self.state.load(pool)
                state = await self._observe(pool, mem)
                floor = self.schedule.floor(pool, self.clock.now())
                if not mem.get("started"):  # first look: the platform is told the replicas we believe in
                    mem["started"] = 1
                    mem["target"] = max(state.replicas_target, floor)
                    await self.scaler.set_replicas(pool, int(mem["target"]))
                    mem["asserted_at"] = self.clock.now()
                    state = await self._observe(pool, mem)
                if floor > state.replicas_target:
                    out.append(await self._apply(pool, "schedule", state, floor, "warm before peak", mem))
                else:
                    await self._reassert_target(pool, state, mem)
                    await self._sync_capacity(pool, state.replicas_ready, state.capacity)
                await self.state.save(pool, mem)
        return out

    async def tick(self, refused: Callable[[str, float], Awaitable[int]] | None = None) -> list[Outcome]:
        """One scheduled look. `refused(pool, window_s)` counts requests turned away for lack of a slot: with
        no waiting queue and no replica there is no load to see, so a refusal is itself an overload."""
        out: list[Outcome] = []
        try:
            out += await self.reconcile()
        except Exception:  # the platform is down or slow: keep looking at the load, retry at the next tick
            log.exception("scaler tick: reconcile failed")
        for pool in self.policies:
            try:
                signal, n = await self._alert(pool, refused)
                if signal:
                    out.append(await self.handle(pool, signal, n))
            except Exception:
                log.exception("scaler tick: pool %s failed", pool)
        return out

    async def _alert(self, pool: str, refused) -> tuple[str | None, int]:
        """The rules of configs/serve/prometheus/rules.yml, evaluated here: overload after `overload_for_s` of
        load, or at once on a refusal; idle whenever traffic is low (the policy itself waits
        `down_quiet_s`)."""
        async with self._lock:
            mem = await self.state.load(pool)
            stats, now = await self.admission.stats(pool), self.clock.now()
            rules, cfg = self.policies[pool].rules, self.settings
            window = min(cfg.refused_window_s, now - mem.get("changed_at", float("-inf")))
            n = await refused(pool, window) if refused and window > 0 else 0
            loaded = stats.capacity and stats.in_flight >= rules.up_load_fraction * stats.capacity
            signal = None
            if n:
                signal = "overload"
            elif loaded:
                if now - mem.setdefault("overload_since", now) >= cfg.overload_for_s:
                    signal = "overload"
            elif stats.capacity and stats.in_flight < cfg.idle_fraction * stats.capacity and not stats.depth:
                signal = "idle"
            if not loaded and not n:
                mem.pop("overload_since", None)
            await self.state.save(pool, mem)
            return signal, n

    async def _observe(self, pool: str, mem: dict[str, float]) -> PoolState:
        stats = await self.admission.stats(pool)
        ready = await self.scaler.ready_replicas(pool)
        rules, now = self.policies[pool].rules, self.clock.now()
        target = int(mem.setdefault("target", max(rules.min_replicas, ready)))
        busy = stats.depth > 0 or (
            stats.capacity and stats.in_flight >= self.settings.busy_fraction * stats.capacity
        )
        if busy or "busy_at" not in mem:
            mem["busy_at"] = now
        return PoolState(
            pool=pool,
            replicas_target=target,
            replicas_ready=ready,
            in_flight=stats.in_flight,
            capacity=stats.capacity,
            queue_depth=stats.depth,
            oldest_wait_s=stats.oldest_wait_s,
            quiet_for_s=now - mem["busy_at"],
        )

    async def _apply(
        self, pool: str, signal: str, state: PoolState, target: int, reason: str, mem: dict[str, float]
    ) -> Outcome:
        cur = state.replicas_target
        applied = target != cur
        if applied:
            if target < cur:  # take the slots away before the replica goes
                await self._sync_capacity(pool, min(state.replicas_ready, target), state.capacity)
            await self.scaler.set_replicas(pool, target)
            mem["target"] = target
            mem["changed_at"] = self.clock.now()
        outcome = Outcome(pool, signal, cur, target, reason, applied)
        self.history.append(outcome)
        del self.history[:-200]
        return outcome

    async def _reassert_target(self, pool: str, state: PoolState, mem: dict[str, float]) -> None:
        """What we remember (target) can outlive the platform's setting: the pool app was stopped or
        redeployed, so min_containers is back to 0 while the memory still says 1. If fewer replicas
        answer than the target, say the target again (setting the same number twice changes nothing)."""
        now = self.clock.now()
        if (
            state.replicas_ready < state.replicas_target
            and now - mem.get("asserted_at", 0.0) >= self.settings.reassert_s
        ):
            await self.scaler.set_replicas(pool, state.replicas_target)
            mem["asserted_at"] = now

    async def _sync_capacity(self, pool: str, ready: int, current: int) -> None:
        wanted = self.policies[pool].capacity_for(ready)
        if wanted != current:
            await self.admission.set_capacity(pool, wanted)

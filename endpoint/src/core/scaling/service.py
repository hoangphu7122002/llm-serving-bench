"""The scaler: turns alerts and a periodic check into replica counts and dispatcher capacity.

Two entry points:
  handle(pool, signal)  an alert fired ('overload' / 'idle'): decide, respect cooldowns, call the platform.
  reconcile()           every few seconds: capacity follows the replicas that really answer, and the warm
                        schedule raises the floor before a peak.
Idempotent: the same alert twice asks the platform for the same count once. Down is slower than up.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from core.ports.admission import Admission
from core.ports.clock import Clock
from core.ports.scaler import Scaler
from core.scaling.policy import ScalingPolicy
from core.scaling.rules import PoolState
from core.scaling.schedule import WarmSchedule


@dataclass(frozen=True)
class ScalerSettings:
    cooldown_up_s: float = 120.0  # after any change, no further step up for this long
    cooldown_down_s: float = 600.0  # after any change, no step down for this long
    busy_fraction: float = 0.3  # in-flight / capacity above this (or a queue) counts as busy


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
    ):
        self.policies, self.scaler, self.admission, self.clock = policies, scaler, admission, clock
        self.schedule = schedule or WarmSchedule()
        self.settings = settings or ScalerSettings()
        self._target: dict[str, int] = {}
        self._changed_at: dict[str, float] = {}
        self._busy_at: dict[str, float] = {}
        self._started: set[str] = set()
        self._lock = asyncio.Lock()
        self.history: list[Outcome] = []

    def pools(self) -> list[str]:
        return list(self.policies)

    async def handle(self, pool: str, signal: str) -> Outcome:
        if pool not in self.policies:
            raise KeyError(pool)
        async with self._lock:
            state = await self._observe(pool)
            now = self.clock.now()
            cur = state.replicas_target
            decision = self.policies[pool].decide(state, signal)
            target = max(decision.target, self.schedule.floor(pool, now))
            reason = decision.reason
            since = now - self._changed_at.get(pool, float("-inf"))
            if target > cur and since < self.settings.cooldown_up_s:
                target, reason = cur, "cooldown"
            elif target < cur and since < self.settings.cooldown_down_s:
                target, reason = cur, "cooldown"
            return await self._apply(pool, signal, state, target, reason)

    async def reconcile(self) -> list[Outcome]:
        """Capacity = ready replicas x slots each; warm floor from the schedule. The first call also tells the
        platform the starting count (at least `min_replicas`), so the scaler owns the minimum."""
        out = []
        async with self._lock:
            for pool in self.policies:
                state = await self._observe(pool)
                floor = self.schedule.floor(pool, self.clock.now())
                if pool not in self._started:  # first look: the platform is told the replicas we believe in
                    self._started.add(pool)
                    await self.scaler.set_replicas(pool, max(state.replicas_target, floor))
                    self._target[pool] = max(state.replicas_target, floor)
                    state = await self._observe(pool)
                if floor > state.replicas_target:
                    out.append(await self._apply(pool, "schedule", state, floor, "warm before peak"))
                else:
                    await self._sync_capacity(pool, state.replicas_ready, state.capacity)
        return out

    async def _observe(self, pool: str) -> PoolState:
        stats = await self.admission.stats(pool)
        ready = await self.scaler.ready_replicas(pool)
        rules, now = self.policies[pool].rules, self.clock.now()
        target = self._target.setdefault(pool, max(rules.min_replicas, ready))
        busy = stats.depth > 0 or (
            stats.capacity and stats.in_flight >= self.settings.busy_fraction * stats.capacity
        )
        if busy or pool not in self._busy_at:
            self._busy_at[pool] = now
        return PoolState(
            pool=pool,
            replicas_target=target,
            replicas_ready=ready,
            in_flight=stats.in_flight,
            capacity=stats.capacity,
            queue_depth=stats.depth,
            oldest_wait_s=stats.oldest_wait_s,
            quiet_for_s=now - self._busy_at[pool],
        )

    async def _apply(self, pool: str, signal: str, state: PoolState, target: int, reason: str) -> Outcome:
        cur = state.replicas_target
        applied = target != cur
        if applied:
            if target < cur:  # take the slots away before the replica goes
                await self._sync_capacity(pool, min(state.replicas_ready, target), state.capacity)
            await self.scaler.set_replicas(pool, target)
            self._target[pool] = target
            self._changed_at[pool] = self.clock.now()
        outcome = Outcome(pool, signal, cur, target, reason, applied)
        self.history.append(outcome)
        del self.history[:-200]
        return outcome

    async def _sync_capacity(self, pool: str, ready: int, current: int) -> None:
        wanted = self.policies[pool].capacity_for(ready)
        if wanted != current:
            await self.admission.set_capacity(pool, wanted)

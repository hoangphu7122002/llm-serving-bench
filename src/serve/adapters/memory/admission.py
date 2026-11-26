"""Slot ledgers in this process: one SlotLedger per pool plus an asyncio event per waiting ticket.
Correct for ONE gateway copy; several copies need a shared store (Redis) implementing the same port."""

from __future__ import annotations

import asyncio

from serve.core.admission.ledger import SlotLedger
from serve.core.admission.stats import PoolStats
from serve.core.admission.ticket import Ticket
from serve.core.ports import Clock


class InMemoryAdmission:
    def __init__(self, clock: Clock, capacity: dict[str, int] | None = None, lease_ttl_s: float = 120.0):
        self.clock, self.lease_ttl_s = clock, lease_ttl_s
        self._ledgers: dict[str, SlotLedger] = {
            pool: SlotLedger(n, lease_ttl_s) for pool, n in (capacity or {}).items()
        }
        self._events: dict[str, asyncio.Event] = {}

    def ledger(self, pool: str) -> SlotLedger:
        return self._ledgers.setdefault(pool, SlotLedger(0, self.lease_ttl_s))

    async def acquire(self, ticket: Ticket) -> bool:
        ledger = self.ledger(ticket.pool)
        self._wake(ledger.expire(self.clock.now()).granted)
        granted = ledger.acquire(ticket, self.clock.now())
        if not granted:
            self._events[ticket.id] = asyncio.Event()
        return granted

    async def wait(self, ticket: Ticket, timeout_s: float) -> bool:
        event = self._events.get(ticket.id)
        if event is None:
            return True  # already granted (or never queued)
        try:
            await asyncio.wait_for(event.wait(), timeout_s)
        except TimeoutError:
            return False
        self._events.pop(ticket.id, None)
        return True

    async def renew(self, ticket: Ticket) -> None:
        self.ledger(ticket.pool).renew(ticket.id, self.clock.now())

    async def release(self, ticket: Ticket) -> None:
        self._wake(self.ledger(ticket.pool).release(ticket.id, self.clock.now()))
        self._events.pop(ticket.id, None)

    async def cancel(self, ticket: Ticket) -> None:
        self._wake(self.ledger(ticket.pool).cancel(ticket.id, self.clock.now()))
        self._events.pop(ticket.id, None)

    async def set_capacity(self, pool: str, slots: int) -> None:
        self._wake(self.ledger(pool).set_capacity(slots, self.clock.now()))

    async def stats(self, pool: str) -> PoolStats:
        ledger, now = self.ledger(pool), self.clock.now()
        self._wake(ledger.expire(now).granted)
        return PoolStats(ledger.in_flight, ledger.capacity, ledger.depth, ledger.oldest_wait_s(now))

    def _wake(self, granted: list[Ticket]) -> None:
        for t in granted:
            if (event := self._events.get(t.id)) is not None:
                event.set()

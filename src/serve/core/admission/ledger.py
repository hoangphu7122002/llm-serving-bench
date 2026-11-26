"""The slot ledger: how many requests a pool may have in flight, and who waits. Deterministic, no I/O.

This is the logic a shared store (Redis + Lua) must reproduce; the tests of this class are the specification
for any adapter. A *lease* frees itself when its holder dies.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field

from serve.core.admission.ticket import Ticket


@dataclass
class Expiry:
    waiting_expired: list[Ticket] = field(default_factory=list)  # ran out of time in the queue: 503
    leases_lapsed: list[Ticket] = field(default_factory=list)  # holder vanished: slot taken back
    granted: list[Ticket] = field(default_factory=list)  # tickets that got a slot because of the above


class SlotLedger:
    def __init__(self, capacity: int = 0, lease_ttl_s: float = 120.0):
        self.capacity = capacity
        self.lease_ttl_s = lease_ttl_s
        self._heap: list[tuple[int, float, int, str]] = []  # (priority, enqueued_at, seq, id)
        self._waiting: dict[str, Ticket] = {}
        self._leases: dict[str, tuple[Ticket, float]] = {}  # id -> (ticket, lease expires at)
        self._seq = 0

    @property
    def in_flight(self) -> int:
        return len(self._leases)

    @property
    def depth(self) -> int:
        return len(self._waiting)

    def oldest_wait_s(self, now: float) -> float:
        return max((now - t.enqueued_at for t in self._waiting.values()), default=0.0)

    def acquire(self, ticket: Ticket, now: float) -> bool:
        """True: the ticket holds a slot now. False: it waits (priority, then arrival order)."""
        if self.in_flight < self.capacity and not self._waiting:
            self._leases[ticket.id] = (ticket, now + self.lease_ttl_s)
            return True
        self._seq += 1
        heapq.heappush(self._heap, (int(ticket.priority), ticket.enqueued_at, self._seq, ticket.id))
        self._waiting[ticket.id] = ticket
        return False

    def renew(self, ticket_id: str, now: float) -> None:
        if ticket_id in self._leases:
            self._leases[ticket_id] = (self._leases[ticket_id][0], now + self.lease_ttl_s)

    def release(self, ticket_id: str, now: float) -> list[Ticket]:
        """Give the slot back; returns the tickets that were granted because of it."""
        self._leases.pop(ticket_id, None)
        return self._grant(now)

    def cancel(self, ticket_id: str, now: float) -> list[Ticket]:
        """The caller left (disconnect, timeout): drop it whether it waited or held a slot."""
        self._waiting.pop(ticket_id, None)
        return self.release(ticket_id, now)

    def set_capacity(self, capacity: int, now: float) -> list[Ticket]:
        self.capacity = capacity
        return self._grant(now)

    def expire(self, now: float) -> Expiry:
        out = Expiry()
        for tid, t in list(self._waiting.items()):
            if now >= t.deadline:
                del self._waiting[tid]
                out.waiting_expired.append(t)
        for tid, (t, until) in list(self._leases.items()):
            if now >= until:
                del self._leases[tid]
                out.leases_lapsed.append(t)
        out.granted = self._grant(now)
        return out

    def _grant(self, now: float) -> list[Ticket]:
        granted: list[Ticket] = []
        while self._heap and self.in_flight < self.capacity:
            *_, tid = heapq.heappop(self._heap)
            ticket = self._waiting.pop(tid, None)
            if ticket is None:  # cancelled or expired earlier: the heap entry is stale
                continue
            self._leases[tid] = (ticket, now + self.lease_ttl_s)
            granted.append(ticket)
        return granted

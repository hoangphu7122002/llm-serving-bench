"""The queue in front of a pool: take a slot now, or wait for one up to T."""

from __future__ import annotations

from enum import Enum

from serve.core.admission.ticket import Ticket
from serve.core.ports import Admission, Clock


class Wait(Enum):
    GRANTED = "granted"
    TIMEOUT = "timeout"
    STILL_WAITING = "still_waiting"


class QueueGate:
    def __init__(self, admission: Admission, clock: Clock, slice_s: float, renew_every_s: float = 30.0):
        self.admission, self.clock, self.slice_s, self.renew_every_s = (
            admission,
            clock,
            slice_s,
            renew_every_s,
        )
        self._renewed: dict[str, float] = {}

    async def pool_empty(self, pool: str) -> bool:
        """No slot at all: no replica yet, so a request waits for one to start (not for a busy one)."""
        return (await self.admission.stats(pool)).capacity == 0

    async def enter(self, ticket: Ticket) -> bool:
        return await self.admission.acquire(ticket)

    async def wait_slice(self, ticket: Ticket) -> Wait:
        """Wait up to `slice_s` (never past the deadline). On timeout the ticket is cancelled."""
        left = ticket.deadline - self.clock.now()
        if left <= 0:
            await self.admission.cancel(ticket)
            return Wait.TIMEOUT
        if await self.admission.wait(ticket, min(left, self.slice_s)):
            return Wait.GRANTED
        return Wait.STILL_WAITING

    async def keepalive(self, ticket: Ticket) -> None:
        """Called while the stream runs; renews the lease at most every `renew_every_s`."""
        now = self.clock.now()
        if now - self._renewed.setdefault(ticket.id, now) >= self.renew_every_s:
            self._renewed[ticket.id] = now
            await self.admission.renew(ticket)

    async def leave(self, ticket: Ticket) -> None:
        """Always called at the end, also on a client disconnect: gives the slot back."""
        self._renewed.pop(ticket.id, None)
        await self.admission.release(ticket)

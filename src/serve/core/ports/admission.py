from __future__ import annotations

from typing import Protocol

from serve.core.admission.stats import PoolStats
from serve.core.admission.ticket import Ticket


class Admission(Protocol):
    """The slot ledger of every pool, shared by all gateway copies. Semantics: core/admission/ledger.py."""

    async def acquire(self, ticket: Ticket) -> bool:
        """True: a slot is held now. False: the ticket waits in the pool queue."""
        ...

    async def wait(self, ticket: Ticket, timeout_s: float) -> bool:
        """After acquire() returned False: True once granted, False when `timeout_s` passed first."""
        ...

    async def renew(self, ticket: Ticket) -> None:
        """Heartbeat of a holder: without it the lease lapses and the slot is given on (long streams)."""
        ...

    async def release(self, ticket: Ticket) -> None: ...

    async def cancel(self, ticket: Ticket) -> None: ...

    async def set_capacity(self, pool: str, slots: int) -> None: ...

    async def stats(self, pool: str) -> PoolStats: ...

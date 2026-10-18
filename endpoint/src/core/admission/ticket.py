"""A request waiting for, or holding, a slot of a pool."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum


class Priority(IntEnum):
    """Lower number is served first inside a pool queue (chat before batch)."""

    CHAT = 0
    BATCH = 1


@dataclass(frozen=True)
class Ticket:
    id: str
    pool: str
    priority: Priority
    department: str
    enqueued_at: float
    deadline: float  # absolute time after which the wait is over (503)

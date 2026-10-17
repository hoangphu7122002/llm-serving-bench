"""Warm pools before a known peak: a floor on the replica count during fixed hours of the week.

Cold start is ~4 min (notes 32, 38), so a reactive rule is late for the 09:00 rush; the schedule starts
replicas ahead of it. It only raises the floor: the alerts still add replicas above it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

DAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")


@dataclass(frozen=True)
class WarmWindow:
    pool: str
    replicas: int
    days: tuple[str, ...]
    start: str  # "HH:MM", local time of `tz`
    end: str
    tz: str

    def covers(self, epoch: float) -> bool:
        local = datetime.fromtimestamp(epoch, ZoneInfo(self.tz))
        if DAYS[local.weekday()] not in self.days:
            return False
        return self.start <= local.strftime("%H:%M") < self.end


class WarmSchedule:
    def __init__(self, windows: list[WarmWindow] | None = None):
        self.windows = list(windows or [])

    def floor(self, pool: str, epoch: float) -> int:
        return max((w.replicas for w in self.windows if w.pool == pool and w.covers(epoch)), default=0)

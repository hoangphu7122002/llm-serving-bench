from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol


class UsageStore(Protocol):
    """Cost each department used in the current window (shared by all gateway copies in production)."""

    async def add(self, department: str, cost: float, now: float) -> None: ...

    async def snapshot(self, now: float) -> Mapping[str, float]: ...

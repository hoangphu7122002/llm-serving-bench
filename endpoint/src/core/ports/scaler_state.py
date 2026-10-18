from __future__ import annotations

from typing import Protocol


class ScalerStateStore(Protocol):
    """What the scaler remembers between two looks at a pool (target, last change, last busy time, how long
    it has been overloaded). In RAM for a long-running scaler; in a table when every look is a new process
    (a scheduled function). One scaler runs at a time: there is no compare-and-set."""

    async def load(self, pool: str) -> dict[str, float]:
        """Saved values of `pool`; empty when none were saved yet."""
        ...

    async def save(self, pool: str, state: dict[str, float]) -> None: ...

"""Scaler memory in this process: lost on restart, enough for a long-running scaler and for tests."""

from __future__ import annotations


class RamScalerState:
    def __init__(self):
        self._saved: dict[str, dict[str, float]] = {}

    async def load(self, pool: str) -> dict[str, float]:
        return dict(self._saved.get(pool, {}))

    async def save(self, pool: str, state: dict[str, float]) -> None:
        self._saved[pool] = dict(state)

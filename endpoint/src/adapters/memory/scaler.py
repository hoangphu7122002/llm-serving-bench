"""A scaler that only remembers what it was asked: tests and local runs."""

from __future__ import annotations


class InMemoryScaler:
    def __init__(self):
        self.target: dict[str, int] = {}
        self.ready: dict[str, int] = {}

    async def set_replicas(self, pool: str, replicas: int) -> None:
        self.target[pool] = replicas

    async def ready_replicas(self, pool: str) -> int:
        return self.ready.get(pool, 0)

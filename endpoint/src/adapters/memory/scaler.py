"""A scaler that only remembers what it was asked: tests and local runs."""

from __future__ import annotations


class InMemoryScaler:
    def __init__(self, instant: bool = False):
        """instant: a requested replica answers at once (a local run); else a test moves `ready` by hand."""
        self.instant = instant
        self.target: dict[str, int] = {}
        self.ready: dict[str, int] = {}

    async def set_replicas(self, pool: str, replicas: int) -> None:
        self.target[pool] = replicas
        if self.instant:
            self.ready[pool] = replicas

    async def ready_replicas(self, pool: str) -> int:
        return self.ready.get(pool, 0)

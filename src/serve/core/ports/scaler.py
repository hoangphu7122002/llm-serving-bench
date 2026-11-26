from __future__ import annotations

from typing import Protocol


class Scaler(Protocol):
    """How a pool gets more or fewer replicas on a given platform (Modal, AWS, Kubernetes, ...)."""

    async def set_replicas(self, pool: str, replicas: int) -> None: ...

    async def ready_replicas(self, pool: str) -> int: ...

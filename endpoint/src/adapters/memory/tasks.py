"""A task queue with a dead-letter queue in this process: tests and local runs (SQS in production)."""

from __future__ import annotations

import itertools
from collections.abc import Mapping


class InMemoryTaskQueue:
    def __init__(self):
        self._ids = itertools.count(1)
        self._ready: dict[str, list[tuple[str, Mapping, int]]] = {}
        self._inflight: dict[str, dict[str, tuple[Mapping, int]]] = {}
        self.dead: dict[str, list[tuple[Mapping, str]]] = {}

    async def send(self, queue: str, task: Mapping, delay_s: float = 0.0) -> str:
        receipt = f"m{next(self._ids)}"
        self._ready.setdefault(queue, []).append((receipt, task, 0))
        return receipt

    async def receive(self, queue: str, max_messages: int = 1) -> list[tuple[str, Mapping, int]]:
        out = []
        for receipt, task, count in self._ready.get(queue, [])[:max_messages]:
            self._ready[queue].remove((receipt, task, count))
            self._inflight.setdefault(queue, {})[receipt] = (task, count + 1)
            out.append((receipt, task, count + 1))
        return out

    async def ack(self, queue: str, receipt: str) -> None:
        self._inflight.get(queue, {}).pop(receipt, None)

    async def dead_letter(self, queue: str, receipt: str, task: Mapping, reason: str) -> None:
        self._inflight.get(queue, {}).pop(receipt, None)
        self.dead.setdefault(queue, []).append((task, reason))

    async def redeliver(self, queue: str) -> None:
        """What the visibility timeout does in SQS: unacked messages come back with a higher count."""
        for receipt, (task, count) in list(self._inflight.get(queue, {}).items()):
            del self._inflight[queue][receipt]
            self._ready.setdefault(queue, []).append((receipt, task, count))

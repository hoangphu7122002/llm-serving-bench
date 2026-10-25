from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol


class TaskQueue(Protocol):
    """Durable queue for batch tasks with a dead-letter queue (SQS in production)."""

    async def send(self, queue: str, task: Mapping, delay_s: float = 0.0) -> str: ...

    async def receive(self, queue: str, max_messages: int = 1) -> list[tuple[str, Mapping, int]]:
        """(receipt, task, receive_count); a message not acked in time is delivered again."""
        ...

    async def ack(self, queue: str, receipt: str) -> None: ...

    async def dead_letter(self, queue: str, receipt: str, task: Mapping, reason: str) -> None:
        """Move a message to the queue's DLQ with the reason and remove it from the queue. The task is passed
        in because SQS cannot read a message back by its receipt."""
        ...

from __future__ import annotations

from typing import Protocol

from core.batch.lifecycle import BatchStatus
from core.batch.model import Batch


class BatchStore(Protocol):
    """State of batch jobs, shared by every Batch API copy and worker (Redis here, a database later).
    Each method is atomic, because workers update the same batch at the same time."""

    async def put(self, batch: Batch) -> None: ...

    async def get(self, batch_id: str) -> Batch | None: ...

    async def transition(self, batch_id: str, old: BatchStatus, new: BatchStatus) -> bool:
        """Compare-and-set: True only for the caller that moved the status from `old` to `new`."""
        ...

    async def record(self, batch_id: str, task_id: int, ok: bool) -> Batch:
        """Count the result of one task, once: a redelivered task counts again as nothing."""
        ...

    async def set_outputs(
        self, batch_id: str, output_file_id: str | None, error_file_id: str | None
    ) -> None: ...

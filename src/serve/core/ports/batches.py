from __future__ import annotations

from typing import Protocol

from serve.core.batch.lifecycle import BatchStatus
from serve.core.batch.model import Batch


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

    async def list_active(self) -> list[Batch]:
        """Batches that are not in a terminal state (the sweeper's worklist)."""
        ...

    async def claim_stale(self, batch_id: str, status: BatchStatus, older_than_s: float) -> bool:
        """True for exactly one caller when the batch is in `status` and untouched for `older_than_s`; the
        claim refreshes `updated_at`, so the next caller must wait that long again."""
        ...

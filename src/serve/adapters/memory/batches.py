"""Batch state in a dict: tests and local runs (Redis when several processes share it)."""

from __future__ import annotations

from dataclasses import replace

from serve.core.batch.lifecycle import BatchStatus
from serve.core.batch.model import Batch
from serve.core.ports.clock import Clock


class InMemoryBatchStore:
    def __init__(self, clock: Clock):
        self.clock = clock
        self._batches: dict[str, Batch] = {}
        self._done: dict[str, set[int]] = {}

    async def put(self, batch: Batch) -> None:
        self._batches[batch.id] = replace(batch, updated_at=self.clock.now())
        self._done[batch.id] = set()

    async def get(self, batch_id: str) -> Batch | None:
        return self._batches.get(batch_id)

    async def transition(self, batch_id: str, old: BatchStatus, new: BatchStatus) -> bool:
        b = self._batches[batch_id]
        if b.status != old:
            return False
        self._batches[batch_id] = replace(b, status=new, updated_at=self.clock.now())
        return True

    async def record(self, batch_id: str, task_id: int, ok: bool) -> Batch:
        b = self._batches[batch_id]
        if task_id not in self._done[batch_id]:
            self._done[batch_id].add(task_id)
            b = replace(
                b, completed=b.completed + ok, failed=b.failed + (not ok), updated_at=self.clock.now()
            )
            self._batches[batch_id] = b
        return b

    async def set_outputs(self, batch_id: str, output_file_id: str | None, error_file_id: str | None) -> None:
        self._batches[batch_id] = replace(
            self._batches[batch_id], output_file_id=output_file_id, error_file_id=error_file_id
        )

    async def list_active(self) -> list[Batch]:
        terminal = {BatchStatus.COMPLETED, BatchStatus.FAILED, BatchStatus.EXPIRED, BatchStatus.CANCELLED}
        return [b for b in self._batches.values() if b.status not in terminal]

    async def claim_stale(self, batch_id: str, status: BatchStatus, older_than_s: float) -> bool:
        b = self._batches[batch_id]
        if b.status != status or self.clock.now() - b.updated_at < older_than_s:
            return False
        self._batches[batch_id] = replace(b, updated_at=self.clock.now())
        return True

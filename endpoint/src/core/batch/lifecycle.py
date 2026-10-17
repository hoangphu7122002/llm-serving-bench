"""The status machine of a batch job (the OpenAI-style Batch API)."""

from __future__ import annotations

from enum import StrEnum


class BatchStatus(StrEnum):
    VALIDATING = "validating"
    IN_PROGRESS = "in_progress"
    FINALIZING = "finalizing"
    COMPLETED = "completed"
    FAILED = "failed"
    EXPIRED = "expired"
    CANCELLED = "cancelled"


class BatchLifecycle:
    NEXT: dict[BatchStatus, set[BatchStatus]] = {
        BatchStatus.VALIDATING: {BatchStatus.IN_PROGRESS, BatchStatus.FAILED, BatchStatus.CANCELLED},
        BatchStatus.IN_PROGRESS: {
            BatchStatus.FINALIZING, BatchStatus.EXPIRED, BatchStatus.CANCELLED, BatchStatus.FAILED,
        },
        BatchStatus.FINALIZING: {BatchStatus.COMPLETED, BatchStatus.FAILED},
    }  # fmt: skip
    TERMINAL = frozenset(
        {BatchStatus.COMPLETED, BatchStatus.FAILED, BatchStatus.EXPIRED, BatchStatus.CANCELLED}
    )

    def advance(self, current: BatchStatus, new: BatchStatus) -> BatchStatus:
        if new not in self.NEXT.get(current, set()):
            raise ValueError(f"batch cannot go from {current} to {new}")
        return new

    def is_terminal(self, status: BatchStatus) -> bool:
        return status in self.TERMINAL

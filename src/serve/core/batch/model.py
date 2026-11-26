"""A batch job as the Batch API shows it."""

from __future__ import annotations

from dataclasses import dataclass, field

from serve.core.batch.lifecycle import BatchStatus


@dataclass(frozen=True)
class Batch:
    id: str
    owner: str  # department
    input_file_id: str
    endpoint: str
    status: BatchStatus
    created_at: float
    expires_at: float
    total: int  # requests in the input file
    completed: int = 0
    failed: int = 0
    output_file_id: str | None = None
    error_file_id: str | None = None
    errors: tuple[str, ...] = ()  # why validation failed
    metadata: dict = field(default_factory=dict)
    updated_at: float = 0.0  # last status change or counted task: what the sweeper reads to see a stuck batch

    def counts(self) -> dict:
        return {"total": self.total, "completed": self.completed, "failed": self.failed}

    @property
    def done(self) -> bool:
        return self.completed + self.failed >= self.total

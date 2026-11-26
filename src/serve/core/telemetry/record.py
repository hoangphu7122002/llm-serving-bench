"""What the gateway measured about one finished request."""

from __future__ import annotations

from dataclasses import dataclass

from serve.core.admission.ticket import Priority


@dataclass(frozen=True)
class RequestRecord:
    pool: str
    department: str
    priority: Priority
    status: int
    queue_wait_s: float
    ttft_s: float | None  # includes the queue wait
    tpot_s: float | None
    finished_at: float

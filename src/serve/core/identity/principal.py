"""Who is calling, after authentication."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Principal:
    """`department` is the unit of fairness; the key itself is never kept after lookup."""

    key_id: str
    department: str
    weight: float = 1.0
    status_frames: bool = False  # opt-in: SSE `status` events while waiting (many clients dislike them)

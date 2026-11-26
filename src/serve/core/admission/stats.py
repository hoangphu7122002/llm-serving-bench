"""What a metrics endpoint and a scaler need to know about a pool's queue."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PoolStats:
    in_flight: int
    capacity: int
    depth: int  # tickets waiting
    oldest_wait_s: float

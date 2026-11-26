from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from serve.core.routing.route import ModelRoute


@dataclass(frozen=True)
class GatewaySettings:
    routes: Mapping[str, ModelRoute]
    weights: Mapping[str, float]  # department -> weight of the fair share
    queue_timeout_s: float = 30.0  # T: the longest wait in our queue, then 503 + Retry-After
    cold_start_timeout_s: float = (
        0.0  # wait this long (if above T) when the pool has no replica yet: it is starting
    )
    status_after_s: float = 1.0  # wait this long before telling an opted-in client it is queued
    rate_capacity: float = 600.0  # requests per window the fleet absorbs (the fair-share pie)
    retry_after_s: float = 5.0
    upstream_retries: int = 1  # extra tries when a pool fails before the first byte

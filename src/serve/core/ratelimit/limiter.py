"""Fair-share rate limit between departments. The caller supplies the usage numbers; nothing is stored here.

Work-conserving: idle capacity is shared, so a department may exceed its fair share while others are quiet.
When the fleet is contended each department is held to its weighted share; above `hard_cap_factor` x the
share (even when idle) it is always refused. Refusal is a 429 (the caller's quota), never a 503.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class LimitDecision:
    allowed: bool
    retry_after_s: float = 0.0
    reason: str = ""


class FairShareLimiter:
    def __init__(
        self,
        capacity: float,
        weights: Mapping[str, float],
        hard_cap_factor: float = 3.0,
        retry_after_s: float = 5.0,
    ):
        """capacity = cost the fleet absorbs per window; weights = department -> weight (default 1)."""
        self.capacity = capacity
        self.weights = dict(weights)
        self.hard_cap_factor = hard_cap_factor
        self.retry_after_s = retry_after_s

    def decide(
        self, department: str, usage: Mapping[str, float], cost: float = 1.0, weight: float | None = None
    ) -> LimitDecision:
        """usage = cost each department used in the current window."""
        weights = dict(self.weights)
        if weight is not None:
            weights[department] = weight
        own = usage.get(department, 0.0)
        w = weights.get(department, 1.0)
        share_all = self.capacity * w / (sum(weights.values()) or 1.0)
        if own + cost > self.hard_cap_factor * share_all:
            return LimitDecision(False, self.retry_after_s, "hard cap")
        if sum(usage.values()) + cost <= self.capacity:
            return LimitDecision(True)  # idle capacity: borrow it
        active = {d for d, u in usage.items() if u > 0} | {department}
        share_active = self.capacity * w / sum(weights.get(d, 1.0) for d in active)
        if own + cost <= share_active:
            return LimitDecision(True)
        return LimitDecision(False, self.retry_after_s, "over fair share while contended")

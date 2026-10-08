"""Capacity search over the number of concurrent users U.

Assumes attainment falls as U grows. Doubles U until a tier fails, then binary-searches the gap.
Every measured load level is cached and reused by all SLO tiers (each measurement costs GPU minutes).
"""

from __future__ import annotations

from collections.abc import Callable

Measure = Callable[[int], dict[str, float]]  # U → {tier: SLO attainment}


class CapacitySearch:
    def __init__(
        self,
        measure: Measure,
        pass_ratio: float,
        start: int = 8,
        max_users: int = 1024,
        rel_tol: float = 0.05,
    ):
        self._measure = measure
        self.rel_tol = rel_tol  # stop bisecting when the gap is within this fraction of the passing U
        self.pass_ratio = pass_ratio
        self.start = start
        self.max_users_cap = max_users
        self.results: dict[int, dict[str, float]] = {}  # U → attainment per tier (resumable input/output)

    def _passes(self, users: int, tier: str) -> bool:
        if users not in self.results:
            self.results[users] = self._measure(users)
        return self.results[users][tier] >= self.pass_ratio

    def max_users(self, tier: str) -> int:
        """Largest passing U found, within rel_tol below the true capacity (exact for small U)."""
        lo, hi = 0, None  # lo passes (0 trivially), hi fails
        u = min(self.start, self.max_users_cap)
        while hi is None:
            if self._passes(u, tier):
                lo = u
                if u == self.max_users_cap:
                    return u
                u = min(u * 2, self.max_users_cap)
            else:
                hi = u
        if lo == 0 and hi > 1:  # the start already failed: search below it
            if not self._passes(1, tier):
                return 0
            lo = 1
        while hi - lo > max(1, int(lo * self.rel_tol)):
            mid = (lo + hi) // 2
            if self._passes(mid, tier):
                lo = mid
            else:
                hi = mid
        return lo

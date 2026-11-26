"""SLO attainment measured at the gateway over a sliding window."""

from __future__ import annotations

from collections import deque

from serve.core.slo.tier import TIERS


class AttainmentWindow:
    """Share of requests that met each tier over the last `window_s` seconds (failed requests are misses)."""

    def __init__(self, window_s: float = 300.0):
        self.window_s = window_s
        self._items: deque[tuple[float, float | None, float | None]] = deque()

    def add(self, at: float, ttft_s: float | None, tpot_s: float | None) -> None:
        self._items.append((at, ttft_s, tpot_s))

    def attainment(self, tier: str, now: float) -> float | None:
        """None when nothing was seen in the window."""
        while self._items and self._items[0][0] < now - self.window_s:
            self._items.popleft()
        if not self._items:
            return None
        t = TIERS[tier]
        return sum(t.met_by(a, b) for _, a, b in self._items) / len(self._items)

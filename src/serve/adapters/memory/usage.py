"""Per-department usage over a sliding window, in this process only (one gateway copy)."""

from __future__ import annotations

from collections import defaultdict, deque


class InMemoryUsageStore:
    def __init__(self, window_s: float = 60.0):
        self.window_s = window_s
        self._items: deque[tuple[float, str, float]] = deque()

    async def add(self, department: str, cost: float, now: float) -> None:
        self._items.append((now, department, cost))

    async def snapshot(self, now: float) -> dict[str, float]:
        while self._items and self._items[0][0] < now - self.window_s:
            self._items.popleft()
        out: dict[str, float] = defaultdict(float)
        for _, dept, cost in self._items:
            out[dept] += cost
        return dict(out)

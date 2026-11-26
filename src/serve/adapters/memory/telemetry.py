"""Request records kept in a list, with SLO attainment per pool over a window. For tests and local runs."""

from __future__ import annotations

from serve.core.slo.window import AttainmentWindow
from serve.core.telemetry.record import RequestRecord


class InMemoryTelemetry:
    def __init__(self, window_s: float = 300.0):
        self.records: list[RequestRecord] = []
        self._window_s = window_s
        self._windows: dict[str, AttainmentWindow] = {}

    def record(self, rec: RequestRecord) -> None:
        self.records.append(rec)
        w = self._windows.setdefault(rec.pool, AttainmentWindow(self._window_s))
        failed = rec.status != 200
        w.add(rec.finished_at, None if failed else rec.ttft_s, None if failed else rec.tpot_s)

    def attainment(self, pool: str, tier: str, now: float) -> float | None:
        w = self._windows.get(pool)
        return None if w is None else w.attainment(tier, now)

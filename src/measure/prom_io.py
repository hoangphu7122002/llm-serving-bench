"""Sample every replica's GET /metrics during a load level (plan l40s-box-routing, 43b). I/O twin of prom.py.

    with PromSampler(replica_set.replica_urls, every_s=5) as s:
        ... run the level ...
    s.rows   # [{"t": epoch s, "replica": i, "series": name, "value": v, "error": ""}, …]

A background thread scrapes each URL + "/metrics" every `every_s` seconds and keeps only measure.prom's
SGLANG_SERIES (the engines need --enable-metrics). A failed scrape never raises: it becomes one row with
series "error", value NaN and the reason (the dry run's fake engine, an engine without --enable-metrics,
a router replica that is down) so the level goes on and the report shows "-". cli.run writes the rows to
levels/metrics_U=<n>[.tag].parquet; scripts/analysis/routing_compare.py cuts them by the level's window_epoch:
queue depth / queue wait / prefix hit per replica, apart from the router's own choices.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence

import httpx

from measure.prom import SGLANG_SERIES, parse_prom


def _get(url: str) -> str:
    r = httpx.get(url, timeout=2.0)
    r.raise_for_status()
    return r.text


class PromSampler:
    def __init__(
        self,
        urls: Sequence[str],
        every_s: float,
        series: tuple[str, ...] = SGLANG_SERIES,
        fetch: Callable[[str], str] = _get,
        clock: Callable[[], float] = time.time,
    ):
        self.urls, self.every_s, self.series = list(urls), float(every_s), series
        self.fetch, self.clock = fetch, clock
        self.rows: list[dict] = []
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def tick(self) -> None:
        """One scrape of every replica (rows appended in replica order)."""
        for i, url in enumerate(self.urls):
            t = self.clock()
            try:
                values = parse_prom(self.fetch(url.rstrip("/") + "/metrics"), self.series)
                rows = [
                    {"t": t, "replica": i, "series": k, "value": v, "error": ""} for k, v in values.items()
                ]
            except Exception as e:  # never stop a level for a scrape
                rows = [
                    {"t": t, "replica": i, "series": "error", "value": float("nan"), "error": repr(e)[:200]}
                ]
            with self._lock:
                self.rows.extend(rows)

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.tick()
            self._stop.wait(self.every_s)

    def __enter__(self) -> PromSampler:
        self._thread = threading.Thread(target=self._loop, name="prom-sampler", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)

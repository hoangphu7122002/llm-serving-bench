"""Pass one request to a pool and stream the answer back, measuring TTFT and TPOT."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass

from serve.core.errors import UpstreamError
from serve.core.gateway.frames import Data, Failed, Frame, Rejected
from serve.core.ports import Upstream


@dataclass
class Timing:
    """Filled while the stream runs; read after it ends."""

    first_s: float | None = None  # time to the first byte
    tpot_s: float | None = None  # mean gap between chunks after the first
    status: int = 200


# Modal `@app.server` with `max_concurrency` refuses an over-limit request with 429 (docs) or 503 (SDK):
# both mean "this replica is full", so both are tried again. The gateway's own 429 never gets here: the
# limiter answers it before any upstream call. An upstream 429 that outlives the retries is a 502.
RETRYABLE_UPSTREAM = frozenset({429, 503})


def is_retryable(status: int | None) -> bool:
    """No status (connection lost), a full replica (429, 503) or a server fault (5xx): retry can help."""
    return status is None or status in RETRYABLE_UPSTREAM or status >= 500


class StreamRelay:
    def __init__(self, upstream: Upstream, retries: int, retry_after_s: float):
        self.upstream, self.retries, self.retry_after_s = upstream, retries, retry_after_s

    async def run(self, pool: str, path: str, body: Mapping, timing: Timing) -> AsyncIterator[Frame]:
        t0 = time.perf_counter()
        last, chunks = t0, 0
        for attempt in range(self.retries + 1):
            try:
                async for chunk in self.upstream.stream(pool, path, body):
                    now = time.perf_counter()
                    if timing.first_s is None:
                        timing.first_s = now - t0
                    last, chunks = now, chunks + 1
                    yield Data(chunk)
                break
            except UpstreamError as e:
                if timing.first_s is None and attempt < self.retries and is_retryable(e.status):
                    continue  # nothing was sent yet: try again, the client never notices
                timing.status = 502
                if timing.first_s is None:
                    yield Rejected(502, str(e), self.retry_after_s)
                else:
                    yield Failed(f"stream broke: {e}")
                return
        if timing.first_s is not None and chunks > 1:
            timing.tpot_s = (last - t0 - timing.first_s) / (chunks - 1)

"""Client health: how late does the load generator's own asyncio event loop run?

At U in the thousands the Python client (one thread, one loop) can become the bottleneck: requests are then
sent and read late, and the engine looks slower than it is. `sample_loop_lag` sleeps `interval_s` in a loop
and records how much later than that it wakes up (ms). Healthy: p99 of a few ms. Above ~50 ms the level's
TTFT / TPOT include client delay (the report warns).
"""

from __future__ import annotations

import asyncio
import time


async def sample_loop_lag(
    out: list[float], interval_s: float = 0.1, times: list[float] | None = None
) -> None:
    """Run until cancelled; append the wake-up delay (ms, ≥ 0) of every tick to `out` and, when `times` is
    given, the tick's time.perf_counter() to `times` (same index: per-second lag, telemetry)."""
    loop = asyncio.get_running_loop()
    last = loop.time()
    while True:
        await asyncio.sleep(interval_s)
        now = loop.time()
        if times is not None:
            times.append(time.perf_counter())
        out.append(max(0.0, now - last - interval_s) * 1000)
        last = now


def lag_summary(samples: list[float]) -> dict[str, float | None]:
    """{client_lag_p99_ms, client_lag_max_ms} of a level (None without samples)."""
    if not samples:
        return {"client_lag_p99_ms": None, "client_lag_max_ms": None}
    v = sorted(samples)
    pos = 0.99 * (len(v) - 1)
    lo = int(pos)
    p99 = v[lo] + (pos - lo) * (v[min(lo + 1, len(v) - 1)] - v[lo])
    return {"client_lag_p99_ms": round(p99, 2), "client_lag_max_ms": round(v[-1], 2)}

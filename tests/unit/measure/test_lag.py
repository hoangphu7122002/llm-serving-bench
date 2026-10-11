"""Client health: event-loop lag sampling."""

import asyncio
import time

from measure.adapters.lag import lag_summary, sample_loop_lag


def test_summary_p99_and_max_and_empty():
    out = lag_summary([1.0] * 98 + [2.0, 100.0])
    assert out["client_lag_max_ms"] == 100.0 and 2.0 <= out["client_lag_p99_ms"] < 100.0
    assert lag_summary([]) == {"client_lag_p99_ms": None, "client_lag_max_ms": None}


def test_a_blocked_loop_shows_as_lag_and_an_idle_one_does_not():
    async def run(block_s: float) -> list[float]:
        samples: list[float] = []
        task = asyncio.create_task(sample_loop_lag(samples, interval_s=0.01))
        await asyncio.sleep(0.05)
        time.sleep(block_s)  # the client blocks its own loop (CPU-bound work)
        await asyncio.sleep(0.05)
        task.cancel()
        return samples

    idle, blocked = asyncio.run(run(0.0)), asyncio.run(run(0.2))
    assert idle and max(idle) < 100
    assert max(blocked) >= 150

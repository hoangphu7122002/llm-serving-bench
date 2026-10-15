"""Embedding sidecar load (plan param VALIDATE_SIDECAR, note 26): open-loop Poisson calls and their verdict.

A small embedding model shares the LLM's GPU. While a validate level runs, calls arrive at `rate_per_s`
(Poisson: exponential gaps, independent of how fast the server answers = open loop), each with
`input_tokens` tokens of text. Per level: n, n_failed, p50 / p95 / p99 latency (ms) of the calls SENT in the
LLM's measurement window, and the verdict against the owner's limit (p95 <= 100 ms per call).
"""

from __future__ import annotations

import random
from collections.abc import Iterator

EMBED_P95_LIMIT_MS = 100.0  # owner's criterion: one call of <= 512 input tokens
MAX_FAILED_SHARE = 0.01  # more failed calls than this = the sidecar does not serve, whatever the latency


def poisson_times(rate_per_s: float, rng: random.Random) -> Iterator[float]:
    """Send times (s from the start, ascending, endless) of a Poisson stream at `rate_per_s`."""
    if rate_per_s <= 0:
        raise ValueError(f"rate_per_s must be > 0, got {rate_per_s}")
    t = 0.0
    while True:
        t += rng.expovariate(rate_per_s)
        yield t


def _pct(values: list[float], q: float) -> float | None:
    """Linear-interpolated percentile (numpy's default), None for no values."""
    if not values:
        return None
    v = sorted(values)
    pos = q * (len(v) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (pos - lo) * (v[hi] - v[lo])


def embed_summary(
    calls: list[dict],
    window_start: float | None = None,
    window_end: float | None = None,
    limit_ms: float = EMBED_P95_LIMIT_MS,
) -> dict:
    """levels/<stem>.embed.json of one level. calls = [{t_send, latency_s, status}] (status "ok" = served);
    only calls sent in [window_start, window_end) count (None = all). Percentiles over the ok calls.
    verdict: "pass" when p95 <= limit_ms and failed share <= MAX_FAILED_SHARE, "no-data" without ok calls."""
    inside = [
        c
        for c in calls
        if (window_start is None or c["t_send"] >= window_start)
        and (window_end is None or c["t_send"] < window_end)
    ]
    ok = [c["latency_s"] * 1000 for c in inside if c["status"] == "ok"]
    n, n_failed = len(inside), len(inside) - len(ok)
    p50, p95, p99 = (_pct(ok, q) for q in (0.50, 0.95, 0.99))
    if not ok:
        verdict = "no-data"
    elif p95 <= limit_ms and n_failed <= MAX_FAILED_SHARE * n:
        verdict = "pass"
    else:
        verdict = "fail"
    return {
        "n": n,
        "n_failed": n_failed,
        "p50_ms": p50,
        "p95_ms": p95,
        "p99_ms": p99,
        "limit_p95_ms": limit_ms,
        "verdict": verdict,
    }

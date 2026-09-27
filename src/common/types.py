"""Shared record types. Times are seconds on one monotonic clock (the client's)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RequestRecord:
    """One finished request as observed by the client."""

    t_send: float
    token_times: tuple[float, ...]  # arrival time of each streamed output token
    in_tok: int
    status: str = "ok"  # "ok", or why it failed (HTTP code, "timeout", …)


@dataclass(frozen=True)
class SLO:
    """One latency tier; a request passes only if it meets both limits."""

    name: str
    ttft_s: float
    tpot_s: float


@dataclass(frozen=True)
class Distribution:
    """Summary of one latency metric over many requests (seconds)."""

    mean: float
    p50: float
    p90: float
    p95: float
    p99: float


@dataclass(frozen=True)
class LoadSummary:
    """Aggregate result of one load level (one value of U) in a capacity run."""

    n: int
    n_failed: int
    ttft: Distribution | None  # None when no request succeeded (overload)
    tpot: Distribution | None  # None also when every answer was a single token
    e2e: Distribution | None
    perceived_tps_p50: float | None  # per-user tokens/s after the first token (latency view)
    total_tps: float  # output tokens/s of the whole service (throughput view)
    attainment: dict[str, float]  # SLO tier name → share of requests meeting it

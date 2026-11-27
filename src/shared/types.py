"""Shared record types. Times are seconds on one monotonic clock (the client's)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RequestRecord:
    """One finished request as observed by the client."""

    t_send: float
    token_times: tuple[float, ...]  # arrival time of each streamed output token
    in_tok: int  # prompt tokens sent (whole conversation so far)
    status: str = "ok"  # "ok", or why it failed (HTTP code, "timeout", …)
    user: int = -1  # simulated user id
    klass: str = ""  # request class: chat / rag / code
    turn: int = 0  # turn index within the user's session
    out_tok: int = 0  # answer length requested
    cached_tok: int = (
        -1
    )  # prompt tokens served from the prefix cache (engine's cache report); -1 = not reported
    answer: str = ""  # the streamed answer text (saved apart from the timings: levels/U=*.answers.parquet)
    prompt_sha: str = ""  # hash of the conversation sent: pairs the same prompt across configs
    adapter: str = ""  # LoRA adapter of the user's session; "" = base model
    retry_after_s: float = -1.0  # the server's Retry-After on a refused request (e.g. 503); -1 = not given
    replica: int = -1  # replica the router picked (its x-router-replica header); -1 = one engine / not said


@dataclass(frozen=True)
class SLO:
    """One latency tier; a request passes only if it meets both limits."""

    name: str
    ttft_s: float
    tpot_s: float
    ttft_by_class: tuple[
        tuple[str, float], ...
    ] = ()  # e.g. (("rag", 2.0),): long prompts need longer prefill

    def ttft_for(self, klass: str) -> float:
        return dict(self.ttft_by_class).get(klass, self.ttft_s)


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
    n_rejected: int = 0  # refused with 503 (admission control): part of n and of n_failed
    reject_rate: float = 0.0  # n_rejected / n; always reported next to attainment


@dataclass(frozen=True)
class ItlSummary:
    """Inter-token gaps pooled over requests: the decode rhythm users feel, stalls included."""

    p50: float
    p99: float
    max: float
    stall_share: float  # fraction of gaps longer than the stall threshold (prefill interruptions)

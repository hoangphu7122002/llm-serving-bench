"""Per-request and aggregate serving metrics.

Definitions follow Inference Engineering §1.4: TTFT is prefill-bound, TPOT/ITL decode-bound.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise

from shared.types import SLO, Distribution, ItlSummary, LoadSummary, RequestRecord


def ttft(r: RequestRecord) -> float:
    """Time to first token: first streamed token minus send time."""
    return r.token_times[0] - r.t_send


def tpot(r: RequestRecord) -> float | None:
    """Time per output token after the first: (last − first) / (n − 1). None for one-token answers."""
    n = len(r.token_times)
    if n < 2:
        return None
    return (r.token_times[-1] - r.token_times[0]) / (n - 1)


def itl(r: RequestRecord) -> list[float]:
    """Inter-token latencies: every gap between consecutive streamed tokens."""
    return [b - a for a, b in pairwise(r.token_times)]


def e2e(r: RequestRecord) -> float:
    """End-to-end latency as the client sees it: last token minus send time."""
    return r.token_times[-1] - r.t_send


def meets(r: RequestRecord, slo: SLO) -> bool:
    """True if the request succeeded and met both TTFT and TPOT limits (TTFT only for one-token answers)."""
    if r.status != "ok" or not r.token_times:
        return False
    per_token = tpot(r)
    return ttft(r) <= slo.ttft_for(r.klass) and (per_token is None or per_token <= slo.tpot_s)


def attainment(records: Sequence[RequestRecord], slo: SLO) -> float:
    """Share of all requests (failed ones included) that met the SLO; 0.0 when no request was measured (a
    level with nobody sending in its window cannot show it meets the SLO)."""
    if not records:
        return 0.0
    return sum(meets(r, slo) for r in records) / len(records)


def prefix_hit_share(records: Sequence[RequestRecord]) -> float | None:
    """Share of prompt tokens served from the prefix cache, over requests whose engine reported it."""
    seen = [r for r in records if r.cached_tok >= 0 and r.in_tok > 0]
    if not seen:
        return None
    return sum(r.cached_tok for r in seen) / sum(r.in_tok for r in seen)


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    """Linear interpolation between closest ranks (numpy's default method)."""
    pos = q * (len(sorted_values) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (pos - lo) * (sorted_values[hi] - sorted_values[lo])


def distribution(values: Sequence[float]) -> Distribution | None:
    """Mean and P50/P90/P95/P99 — LLM latency is right-skewed, so the mean alone misleads.
    None for no values."""
    if not values:
        return None
    v = sorted(values)
    return Distribution(
        mean=sum(v) / len(v),
        p50=_percentile(v, 0.50),
        p90=_percentile(v, 0.90),
        p95=_percentile(v, 0.95),
        p99=_percentile(v, 0.99),
    )


def summarize(records: Sequence[RequestRecord], slos: Sequence[SLO], window_s: float) -> LoadSummary:
    """Summarize one load level: latency distributions over successful requests,
    throughput over the measurement window, SLO attainment over all requests."""
    ok = [r for r in records if r.status == "ok" and r.token_times]
    tpots = [t for t in (tpot(r) for r in ok) if t is not None]
    tpot_dist = distribution(tpots)
    return LoadSummary(
        n=len(records),
        n_failed=len(records) - len(ok),
        ttft=distribution([ttft(r) for r in ok]),
        tpot=tpot_dist,
        e2e=distribution([e2e(r) for r in ok]),
        perceived_tps_p50=1 / tpot_dist.p50 if tpot_dist else None,
        total_tps=sum(len(r.token_times) for r in ok) / window_s,
        attainment={slo.name: attainment(records, slo) for slo in slos},
        n_rejected=n_rejected(records),
        reject_rate=reject_rate(records),
    )


REJECT_STATUS = "503"  # admission control's refusal (gateway, note 16 §9.2); also an engine's own 503


def n_rejected(records: Sequence[RequestRecord]) -> int:
    """Requests refused with 503. They stay in `n` and count as FAILED in attainment: never report the
    attainment of the admitted requests alone as pass / fail."""
    return sum(r.status == REJECT_STATUS for r in records)


def reject_rate(records: Sequence[RequestRecord]) -> float:
    """Share of all requests refused with 503 (0 for no records)."""
    return n_rejected(records) / len(records) if records else 0.0


def itl_summary(records: Sequence[RequestRecord], stall_s: float = 0.1) -> ItlSummary | None:
    """Pool every inter-token gap of successful requests; stalls are gaps longer than stall_s."""
    gaps = sorted(g for r in records if r.status == "ok" for g in itl(r))
    if not gaps:
        return None
    return ItlSummary(
        p50=_percentile(gaps, 0.50),
        p99=_percentile(gaps, 0.99),
        max=gaps[-1],
        stall_share=sum(g > stall_s for g in gaps) / len(gaps),
    )

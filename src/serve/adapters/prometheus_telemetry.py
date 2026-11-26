"""Request metrics for Prometheus: counters and TTFT / TPOT / queue-wait histograms per pool.
Vendor-neutral format, but the library is a dependency, so it lives here. SLO attainment is computed by
Prometheus recording rules from these histograms (docs/ops, later), not here."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest

from serve.core.telemetry.record import RequestRecord

_LATENCY = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0)  # seconds; 0.5 / 1 / 2 are the tier limits
_TOKEN = (0.01, 0.02, 0.03, 0.05, 0.1, 0.2)  # seconds; 0.03 / 0.05 / 0.1 are the tier limits


class PrometheusTelemetry:
    def __init__(self, registry: CollectorRegistry | None = None):
        self.registry = registry or CollectorRegistry()
        r = self.registry
        self.requests = Counter(
            "gateway_requests", "requests by outcome", ["pool", "department", "status"], registry=r
        )
        self.ttft = Histogram(
            "gateway_ttft_seconds",
            "time to first token incl. queue wait",
            ["pool"],
            buckets=_LATENCY,
            registry=r,
        )
        self.tpot = Histogram(
            "gateway_tpot_seconds", "mean time per output token", ["pool"], buckets=_TOKEN, registry=r
        )
        self.wait = Histogram(
            "gateway_queue_wait_seconds", "wait for a slot", ["pool"], buckets=_LATENCY, registry=r
        )

    def record(self, rec: RequestRecord) -> None:
        self.requests.labels(rec.pool, rec.department, str(rec.status)).inc()
        self.wait.labels(rec.pool).observe(rec.queue_wait_s)
        if rec.ttft_s is not None:
            self.ttft.labels(rec.pool).observe(rec.ttft_s)
        if rec.tpot_s is not None:
            self.tpot.labels(rec.pool).observe(rec.tpot_s)

    def render(self) -> bytes:
        return generate_latest(self.registry)

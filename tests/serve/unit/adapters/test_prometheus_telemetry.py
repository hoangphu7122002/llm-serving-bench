from serve.adapters.prometheus_telemetry import PrometheusTelemetry
from serve.core.admission.ticket import Priority
from serve.core.telemetry.record import RequestRecord


def test_records_become_counters_and_histograms_per_pool():
    t = PrometheusTelemetry()
    t.record(RequestRecord("llm-short", "sales", Priority.CHAT, 200, 0.2, 0.45, 0.03, 1.0))
    t.record(RequestRecord("llm-short", "sales", Priority.CHAT, 503, 30.0, None, None, 2.0))
    text = t.render().decode()
    assert 'gateway_requests_total{department="sales",pool="llm-short",status="200"} 1.0' in text
    assert 'gateway_requests_total{department="sales",pool="llm-short",status="503"} 1.0' in text
    assert 'gateway_ttft_seconds_count{pool="llm-short"} 1.0' in text  # a failed request has no TTFT
    assert 'gateway_queue_wait_seconds_count{pool="llm-short"} 2.0' in text

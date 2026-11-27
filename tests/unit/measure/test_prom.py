"""Prometheus text of the replicas' GET /metrics (plan l40s-box-routing, 43b): pure parsing + the sampler
thread with a fake fetch. No processes, no network."""

import math

from measure.prom import SGLANG_SERIES, parse_prom
from measure.prom_io import PromSampler

TEXT = """# HELP sglang:num_queue_reqs The number of requests in the waiting queue.
# TYPE sglang:num_queue_reqs gauge
sglang:num_queue_reqs{model_name="default",engine_type="unified"} 7.0
sglang:num_running_reqs{model_name="default"} 120.0
sglang:queue_time_seconds_bucket{le="0.1",model_name="default"} 3.0
sglang:queue_time_seconds_sum{model_name="default"} 12.5
sglang:queue_time_seconds_count{model_name="default"} 50.0
sglang:cached_tokens_total{model_name="default", label="a b"} 100.0
sglang:cached_tokens_total{model_name="default", label="c"} 20.0
sglang:gen_throughput{model_name="default"} 900.0
vllm:num_requests_waiting 3
"""


def test_parse_keeps_only_the_named_series_and_sums_label_sets():
    got = parse_prom(TEXT, SGLANG_SERIES)
    assert got["sglang:num_queue_reqs"] == 7.0 and got["sglang:num_running_reqs"] == 120.0
    assert got["sglang:queue_time_seconds_sum"] == 12.5 and got["sglang:queue_time_seconds_count"] == 50.0
    assert got["sglang:cached_tokens_total"] == 120.0  # two label sets (one value with a space)
    assert "sglang:gen_throughput" not in got and "vllm:num_requests_waiting" not in got
    assert not any(k.endswith("_bucket") for k in got)


def test_parse_ignores_garbage_and_empty_text():
    assert parse_prom("", SGLANG_SERIES) == {}
    assert parse_prom("sglang:num_queue_reqs notanumber\n#x\n\n", SGLANG_SERIES) == {}


def test_counters_may_come_without_the_total_suffix():
    assert parse_prom("sglang:prompt_tokens 5\n", SGLANG_SERIES) == {"sglang:prompt_tokens_total": 5.0}


def test_sampler_rows_one_per_replica_series_and_tick_errors_recorded_not_raised():
    calls = []

    def fetch(url: str) -> str:
        calls.append(url)
        if "b" in url:
            raise OSError("connection refused")
        return "sglang:num_queue_reqs 4\n"

    clock = iter(float(t) for t in range(100, 200))
    with PromSampler(["http://a", "http://b"], every_s=60, fetch=fetch, clock=lambda: next(clock)) as s:
        s.tick()  # one deterministic tick (the thread may add more)
    assert "http://a/metrics" in calls and "http://b/metrics" in calls
    ok = [r for r in s.rows if r["replica"] == 0]
    bad = [r for r in s.rows if r["replica"] == 1]
    assert ok and all(r["series"] == "sglang:num_queue_reqs" and r["value"] == 4.0 for r in ok)
    assert bad and all(r["series"] == "error" and "connection refused" in r["error"] for r in bad)
    assert all(math.isnan(r["value"]) for r in bad)
    assert all(r["t"] >= 100 for r in s.rows)

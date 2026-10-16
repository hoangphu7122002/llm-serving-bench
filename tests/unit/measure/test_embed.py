"""Embedding sidecar load (note 26): Poisson send times, per-level latency stats, the 100 ms p95 verdict."""

import itertools
import random

import pytest

from measure.domain.embed import (
    capacity_at_slo,
    embed_capacity,
    embed_summary,
    ladder_stats,
    poisson_times,
    request_inputs,
    request_modes,
    saturation,
)


def test_poisson_times_are_ascending_at_about_the_rate():
    t = list(itertools.takewhile(lambda x: x < 100.0, poisson_times(20.0, random.Random(1))))
    assert t == sorted(t) and 0 < t[0]
    assert 1800 <= len(t) <= 2200  # 2000 expected, sd ~45
    assert (
        list(itertools.islice(poisson_times(20.0, random.Random(1)), len(t))) == t
    )  # same seed, same stream
    with pytest.raises(ValueError):
        next(poisson_times(0, random.Random(1)))


def _calls(latencies_ms, status="ok", t0=0.0):
    return [{"t_send": t0 + i, "latency_s": ms / 1000, "status": status} for i, ms in enumerate(latencies_ms)]


def test_summary_percentiles_and_a_pass_under_the_limit():
    s = embed_summary(_calls(range(1, 101)))  # 1..100 ms
    assert (s["n"], s["n_failed"]) == (100, 0)
    assert s["p50_ms"] == pytest.approx(50.5) and s["p95_ms"] == pytest.approx(95.05)
    assert s["p99_ms"] == pytest.approx(99.01) and s["verdict"] == "pass" and s["limit_p95_ms"] == 100.0


def test_summary_fails_above_the_p95_limit_or_with_too_many_failed_calls():
    assert embed_summary(_calls([150] * 20))["verdict"] == "fail"
    assert embed_summary(_calls([10] * 20), limit_ms=5)["verdict"] == "fail"
    failed = _calls([10] * 95) + _calls([0] * 5, status="http_503", t0=95)
    s = embed_summary(failed)
    assert (s["n"], s["n_failed"], s["p95_ms"]) == (100, 5, pytest.approx(10)) and s["verdict"] == "fail"


def test_summary_counts_only_calls_sent_in_the_llm_window_and_says_no_data_without_ok_calls():
    s = embed_summary(_calls([10] * 10), window_start=2, window_end=5)  # t_send 2, 3, 4
    assert s["n"] == 3
    empty = embed_summary(_calls([10] * 3, status="ConnectError"))
    assert empty["verdict"] == "no-data" and empty["p95_ms"] is None and empty["n_failed"] == 3


# ---- embedding capacity probe (PROBE_MODE embedding, note 29) ----


def test_request_modes_default_to_single_query_and_32_input_batch_and_are_checked():
    m = request_modes(None)
    assert (m["single"]["inputs"], m["single"]["tokens"]) == (1, 512)
    assert (m["batch"]["inputs"], m["batch"]["tokens"]) == (32, 512) and m["batch"]["concurrency"] is None
    own = request_modes({"b": {"inputs": 8, "tokens": 256, "concurrency": [1, 2]}})
    assert own == {"b": {"inputs": 8, "tokens": 256, "concurrency": [1, 2]}}
    with pytest.raises(ValueError):
        request_modes({"bad": {"inputs": 0}})


def test_request_inputs_single_vs_batch_walk_the_pool_and_wrap():
    pool = [f"t{i}" for i in range(5)]
    assert request_inputs(pool, 1, 0) == ["t0"] and request_inputs(pool, 1, 7) == ["t2"]
    assert request_inputs(pool, 3, 0) == ["t0", "t1", "t2"] and request_inputs(pool, 3, 1) == [
        "t3",
        "t4",
        "t0",
    ]


def _ended(latencies_ms, status="ok"):  # call i sent at i s, latency as given
    return [
        {"t_send": float(i), "latency_s": ms / 1000, "status": status} for i, ms in enumerate(latencies_ms)
    ]


def test_ladder_stats_counts_calls_ending_in_the_window_and_scales_by_inputs_and_tokens():
    calls = _ended([500] * 10) + [{"t_send": 6.9, "latency_s": 5.0, "status": "ok"}]  # ends after the window
    s = ladder_stats(calls, 2.0, 7.0, inputs=32, tokens=512)  # ends 2.5 ... 6.5 → 5 calls
    assert (s["n"], s["n_failed"], s["window_s"]) == (5, 0, 5.0)
    assert s["calls_per_s"] == 1.0 and s["inputs_per_s"] == 32.0 and s["tokens_per_s"] == 16384
    assert s["p50_ms"] == s["p95_ms"] == s["max_ms"] == 500.0
    bad = ladder_stats(_ended([10] * 4, status="http_503"), 0.0, 10.0, 1, 512)
    assert (bad["n"], bad["n_failed"], bad["calls_per_s"], bad["p95_ms"]) == (4, 4, 0.0, None)


def _row(c, calls, p95, failed=0, inputs=1, variant="v", request="single"):
    return {
        "variant": variant,
        "request": request,
        "concurrency": c,
        "status": "ok",
        "n": 100,
        "n_failed": failed,
        "calls_per_s": calls,
        "inputs_per_s": calls * inputs,
        "tokens_per_s": calls * inputs * 512,
        "p95_ms": p95,
    }


def test_capacity_at_slo_is_the_most_calls_per_s_with_p95_under_the_limit_and_no_failure():
    rows = [_row(1, 50, 20), _row(8, 300, 60), _row(16, 400, 95, failed=1), _row(32, 450, 140)]
    assert capacity_at_slo(rows) == {
        "concurrency": 8,
        "calls_per_s": 300,
        "inputs_per_s": 300,
        "tokens_per_s": 153600,
        "p95_ms": 60,
    }
    assert capacity_at_slo(rows, limit_ms=10) is None
    assert (
        capacity_at_slo([{"variant": "v", "request": "single", "concurrency": 1, "status": "failed"}]) is None
    )


def test_saturation_is_the_most_tokens_per_s_whatever_the_latency():
    rows = [_row(1, 5, 300, inputs=32), _row(16, 20, 4000, inputs=32), _row(64, 19, 9000, inputs=32)]
    assert saturation(rows)["concurrency"] == 16 and saturation(rows)["tokens_per_s"] == 20 * 32 * 512
    assert saturation([]) is None


def test_embed_capacity_has_one_entry_per_variant_and_request_mode():
    rows = [_row(1, 50, 20), _row(1, 5, 300, inputs=32, request="batch"), _row(1, 60, 15, variant="w")]
    out = embed_capacity(rows)
    assert [(c["variant"], c["request"]) for c in out] == [("v", "batch"), ("v", "single"), ("w", "single")]
    assert out[0]["at_slo"] is None and out[0]["saturation"]["tokens_per_s"] == 5 * 32 * 512
    assert out[1]["at_slo"]["calls_per_s"] == 50 and out[1]["limit_p95_ms"] == 100.0

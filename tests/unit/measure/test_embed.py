"""Embedding sidecar load (note 26): Poisson send times, per-level latency stats, the 100 ms p95 verdict."""

import itertools
import random

import pytest

from measure.domain.embed import embed_summary, poisson_times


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

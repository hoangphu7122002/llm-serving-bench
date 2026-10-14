"""Behaviour of per-request and aggregate serving metrics (TTFT, TPOT, ITL, SLO attainment)."""

import pytest

import measure.domain.metrics as m
from shared.types import SLO, RequestRecord


def record(t_send: float, token_times: list[float], **kw) -> RequestRecord:
    return RequestRecord(t_send=t_send, token_times=tuple(token_times), in_tok=kw.pop("in_tok", 100), **kw)


def test_ttft_is_time_from_send_to_first_token():
    r = record(t_send=10.0, token_times=[10.25, 10.30, 10.35])
    assert m.ttft(r) == pytest.approx(0.25)


def test_tpot_is_mean_gap_after_the_first_token():
    # 4 tokens, last arrives 0.30 s after the first → 3 gaps of 0.10 s
    r = record(t_send=0.0, token_times=[0.5, 0.6, 0.7, 0.8])
    assert m.tpot(r) == pytest.approx(0.10)


def test_tpot_is_undefined_for_a_single_token_answer():
    r = record(t_send=0.0, token_times=[0.5])
    assert m.tpot(r) is None


def test_itl_lists_every_gap_between_consecutive_tokens():
    r = record(t_send=0.0, token_times=[0.5, 0.6, 0.9])
    assert m.itl(r) == pytest.approx([0.1, 0.3])


def test_e2e_is_time_from_send_to_last_token():
    r = record(t_send=2.0, token_times=[2.5, 2.6, 3.0])
    assert m.e2e(r) == pytest.approx(1.0)


STANDARD = SLO(name="standard", ttft_s=1.0, tpot_s=0.050)


def test_request_meets_slo_when_both_ttft_and_tpot_are_within_limits():
    r = record(t_send=0.0, token_times=[0.8, 0.84, 0.88])  # TTFT 0.8 s, TPOT 40 ms
    assert m.meets(r, STANDARD)


def test_request_misses_slo_when_either_limit_is_exceeded():
    slow_first = record(t_send=0.0, token_times=[1.2, 1.24, 1.28])  # TTFT 1.2 s
    slow_decode = record(t_send=0.0, token_times=[0.5, 0.6, 0.7])  # TPOT 100 ms
    assert not m.meets(slow_first, STANDARD)
    assert not m.meets(slow_decode, STANDARD)


def test_single_token_answer_is_judged_on_ttft_only():
    assert m.meets(record(t_send=0.0, token_times=[0.5]), STANDARD)


def test_failed_request_never_meets_slo():
    r = record(t_send=0.0, token_times=[], status="error")
    assert not m.meets(r, STANDARD)


def test_attainment_is_share_of_all_requests_meeting_the_slo_failures_included():
    good = record(t_send=0.0, token_times=[0.5, 0.52])
    slow = record(t_send=0.0, token_times=[2.0, 2.02])
    failed = record(t_send=0.0, token_times=[], status="timeout")
    assert m.attainment([good, good, slow, failed], STANDARD) == pytest.approx(0.5)


def test_distribution_reports_mean_and_linear_interpolated_percentiles():
    d = m.distribution([1.0, 2.0, 3.0, 4.0, 5.0])
    assert (d.mean, d.p50) == pytest.approx((3.0, 3.0))
    # numpy "linear": p90 index = 0.9 × (5 − 1) = 3.6 → 4 + 0.6 × (5 − 4)
    assert (d.p90, d.p95, d.p99) == pytest.approx((4.6, 4.8, 4.96))


STRICT = SLO(name="strict", ttft_s=0.5, tpot_s=0.030)


def test_summary_of_a_load_level():
    fast = record(t_send=0.0, token_times=[0.2, 0.22, 0.24, 0.26])  # 4 tokens, TTFT 0.2, TPOT 20 ms
    slower = record(t_send=1.0, token_times=[1.8, 1.84, 1.88])  # 3 tokens, TTFT 0.8, TPOT 40 ms
    failed = record(t_send=2.0, token_times=[], status="error")

    s = m.summarize([fast, slower, failed], slos=[STRICT, STANDARD], window_s=10.0)

    assert (s.n, s.n_failed) == (3, 1)
    # latency distributions use successful requests only
    assert (s.ttft.p50, s.tpot.p50) == pytest.approx((0.5, 0.030))
    assert s.perceived_tps_p50 == pytest.approx(1 / 0.030)  # per-user tokens/s after the first token
    assert s.total_tps == pytest.approx((4 + 3) / 10.0)  # system throughput over the window
    # attainment counts the failure: strict → only `fast`; standard → `fast` and `slower`
    assert s.attainment == pytest.approx({"strict": 1 / 3, "standard": 2 / 3})


def test_summary_when_every_request_failed_reports_zero_attainment_and_no_latencies():
    # happens at the top of a capacity search, when the engine is overloaded
    failed = [record(t_send=0.0, token_times=[], status="timeout") for _ in range(3)]

    s = m.summarize(failed, slos=[STANDARD], window_s=10.0)

    assert (s.n, s.n_failed) == (3, 3)
    assert s.ttft is None and s.tpot is None and s.e2e is None and s.perceived_tps_p50 is None
    assert s.total_tps == 0.0
    assert s.attainment == {"standard": 0.0}


def test_a_level_with_no_request_in_its_window_has_zero_attainment_not_a_crash():
    # few users + a short window (a busy CPU, a slow first request): nobody sent inside the window. It used to
    # raise ZeroDivisionError and kill the whole capacity search; nothing measured cannot pass the SLO
    s = m.summarize([], slos=[STANDARD], window_s=0.8)

    assert (s.n, s.n_failed, s.total_tps) == (0, 0, 0.0)
    assert s.attainment == {"standard": 0.0} and m.attainment([], STANDARD) == 0.0


def test_itl_summary_pools_every_gap_and_counts_stalls():
    smooth = record(t_send=0.0, token_times=[0.1, 0.12, 0.14, 0.16])  # three 20 ms gaps
    stalled = record(t_send=0.0, token_times=[0.1, 0.12, 0.42, 0.44])  # one 300 ms stall
    failed = record(t_send=0.0, token_times=[], status="error")
    s = m.itl_summary([smooth, stalled, failed], stall_s=0.1)
    assert s.p50 == pytest.approx(0.02)
    assert s.max == pytest.approx(0.30)
    assert s.stall_share == pytest.approx(1 / 6)  # 1 of 6 gaps is longer than 100 ms


def test_a_tier_can_give_one_class_a_longer_ttft_limit():
    # long RAG prompts need ~1 s of prefill alone: standard allows them 2 s, chat keeps 1 s
    slo = SLO(name="standard", ttft_s=1.0, tpot_s=0.050, ttft_by_class=(("rag", 2.0),))
    rag = RequestRecord(t_send=0.0, token_times=(1.5, 1.52), in_tok=4000, klass="rag")
    chat = RequestRecord(t_send=0.0, token_times=(1.5, 1.52), in_tok=600, klass="chat")
    assert m.meets(rag, slo) and not m.meets(chat, slo)
    assert slo.ttft_for("rag") == 2.0 and slo.ttft_for("code") == 1.0


def test_prefix_hit_share_counts_only_requests_with_a_cache_report():
    recs = [
        RequestRecord(0.0, (0.1,), in_tok=1000, cached_tok=900),
        RequestRecord(0.0, (0.1,), in_tok=1000, cached_tok=0),
        RequestRecord(0.0, (0.1,), in_tok=5000, cached_tok=-1),  # not reported → ignored
    ]
    assert m.prefix_hit_share(recs) == 0.45
    assert m.prefix_hit_share(recs[2:]) is None

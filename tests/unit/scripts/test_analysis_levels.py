"""Level-analysis helpers: file name, SLO limits, TPOT, buckets, in-flight and prefill-pending counts."""

import math

import numpy as np
from script_loader import load_script

lv = load_script("analysis/levels")


def test_level_users_only_matches_level_files():
    assert lv.level_users("U=150.parquet") == 150
    assert lv.level_users("gpu_U=150.parquet") is None
    assert lv.level_users("U=150.answers.parquet") is None


def test_slo_limits_by_class():
    assert lv.ttft_limit("chat", "standard") == 1.0
    assert lv.ttft_limit("code", "standard") == 2.0
    assert lv.ttft_limit("rag", "strict") == 1.0
    assert lv.tpot_limit("strict") == 0.03


def test_tpot_single_token_is_nan():
    assert math.isnan(lv.tpot([1.0]))
    assert abs(lv.tpot([1.0, 1.1, 1.3]) - 0.15) < 1e-9


def test_in_tok_bucket_edges():
    assert [lv.in_tok_bucket(x) for x in (10, 999, 1000, 1999, 2000, 3999, 4000, 9000)] == [
        "<1k", "<1k", "1-2k", "1-2k", "2-4k", "2-4k", ">=4k", ">=4k",
    ]  # fmt: skip


def test_in_flight_counts_others_only():
    send = np.array([0.0, 1.0, 2.0, 5.0])
    end = np.array([3.0, 4.0, 2.5, 6.0])
    # at 0: none; at 1: req0; at 2: req0, req1; at 5: none (all done)
    assert in_flight(send, end) == [0, 1, 2, 0]


def in_flight(send, end):
    return lv.in_flight_at_send(send, end).tolist()


def test_in_prefill_counts_pending_first_token_and_filters_by_length():
    send = np.array([0.0, 1.0, 2.0])
    first = np.array([1.5, 3.0, 2.5])
    tok = np.array([5000, 500, 100])
    assert lv.in_prefill_at_send(send, first, tok).tolist() == [0, 1, 1]
    assert lv.in_prefill_at_send(send, first, tok, min_tok=3000).tolist() == [0, 1, 0]


def test_tokens_in_window():
    assert lv.tokens_in_window([[0.5, 1.5, 2.5], [1.0, 9.0]], 1.0, 2.0) == 2

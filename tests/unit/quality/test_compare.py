"""Comparing a candidate configuration's next-token distributions with the bf16 reference."""

import math

import pytest

from quality.domain.compare import Comparison, Position, aggregate, compare_sequences, topk_kl, within_noise

LN = math.log


def test_kl_is_zero_for_identical_distributions():
    p = {"a": LN(0.7), "b": LN(0.2), "c": LN(0.05)}
    assert topk_kl(p, p) == pytest.approx(0.0, abs=1e-12)


def test_kl_counts_mass_outside_the_top_k_as_one_tail_bucket():
    ref = {"a": LN(0.7), "b": LN(0.2)}  # tail 0.1
    cand = {"a": LN(0.5), "b": LN(0.3)}  # tail 0.2
    expected = 0.7 * LN(0.7 / 0.5) + 0.2 * LN(0.2 / 0.3) + 0.1 * LN(0.1 / 0.2)
    assert topk_kl(ref, cand) == pytest.approx(expected)


def test_token_missing_from_the_candidate_top_k_takes_its_share_of_the_candidate_tail():
    ref = {"a": LN(0.6), "b": LN(0.3)}
    cand = {"a": LN(0.6), "c": LN(0.3)}  # "b" not in candidate top-k → tail 0.1 shared by b and the rest
    assert topk_kl(ref, cand) > 0.0 and math.isfinite(topk_kl(ref, cand))


def pos(token, **top):
    return Position(token=token, top={t: LN(v) for t, v in top.items()})


def test_sequences_are_compared_only_up_to_the_first_diverging_token():
    ref = [pos("A", A=0.9, B=0.1), pos("B", B=0.8, C=0.2), pos("C", C=0.9, D=0.1)]
    cand = [pos("A", A=0.8, B=0.2), pos("X", X=0.6, B=0.4), pos("Q", Q=1.0)]
    r = compare_sequences(ref, cand)
    assert r.matched == 1  # first token agrees, second diverges
    assert r.compared == 2  # KL is measured at the matched position and at the divergence point
    assert r.top1_agree == pytest.approx(1 / 2)
    assert r.mean_kl > 0


def test_aggregate_weights_every_compared_position_equally():
    a = Comparison(compared=10, matched=10, top1_agree=1.0, mean_kl=0.01)
    b = Comparison(compared=2, matched=1, top1_agree=0.5, mean_kl=0.10)
    agg = aggregate([a, b])
    assert agg.compared == 12 and agg.matched == 11
    assert agg.top1_agree == pytest.approx(11 / 12)
    assert agg.mean_kl == pytest.approx((10 * 0.01 + 2 * 0.10) / 12)


NOISE = Comparison(compared=1000, matched=990, top1_agree=0.99, mean_kl=0.002)  # bf16 vs bf16 re-run


def test_candidate_passes_when_indistinguishable_from_run_to_run_noise():
    assert within_noise(Comparison(1000, 985, 0.985, 0.003), NOISE)


def test_candidate_fails_when_it_drifts_clearly_beyond_the_noise():
    assert not within_noise(Comparison(1000, 900, 0.90, 0.003), NOISE)  # agrees far less often
    assert not within_noise(Comparison(1000, 990, 0.99, 0.050), NOISE)  # distributions far apart

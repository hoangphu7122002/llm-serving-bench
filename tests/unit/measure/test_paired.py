"""Paired A/B design: ABBA order, paired differences, bootstrap interval."""

import pytest

from measure.domain.paired import abba_order, bootstrap_interval, paired_differences, paired_verdict


def test_abba_order_alternates_the_first_side_and_keeps_one_seed_per_pair():
    assert abba_order([1, 2]) == [("A", 1), ("B", 1), ("B", 2), ("A", 2)]
    assert abba_order([7, 8, 9])[4:] == [("A", 9), ("B", 9)]
    with pytest.raises(ValueError):
        abba_order([1, 1])


def test_paired_differences_use_shared_seeds_only():
    assert paired_differences({1: 0.90, 2: 0.85, 3: 0.80}, {1: 0.92, 2: 0.88}) == pytest.approx([0.02, 0.03])


def test_bootstrap_interval_is_seeded_and_brackets_the_mean():
    diffs = [0.02, 0.03, 0.01, 0.025, 0.015, 0.02]
    out = bootstrap_interval(diffs, n_boot=2000)
    assert out == bootstrap_interval(diffs, n_boot=2000)  # same input, same interval
    assert out["n"] == 6 and out["lo"] <= out["mean"] <= out["hi"] and out["lo"] > 0
    assert bootstrap_interval([]) == {"n": 0, "mean": None, "lo": None, "hi": None}
    assert bootstrap_interval([0.01])["lo"] is None


def test_paired_verdict_readings():
    a = {s: 0.90 for s in range(1, 7)}
    better = paired_verdict(a, {s: 0.90 + 0.02 + 0.001 * s for s in a})
    assert better["reading"] == "B better" and better["level"] == 0.95
    noise = paired_verdict(a, {s: 0.90 + (0.02 if s % 2 else -0.02) for s in a})
    assert noise["reading"] == "inside noise"
    assert paired_verdict(a, {s: 0.85 for s in a})["reading"] == "B worse"
    assert paired_verdict(a, {1: 0.95})["reading"] == "too few pairs"

"""F3 step 4: arrival rate, peak factor and burstiness on hand-made timestamps."""

import numpy as np
import pytest

from workload.analysis.s4_arrivals.adapters import arrival_table, plot_arrivals
from workload.analysis.s4_arrivals.domain import (
    bucket_counts,
    hour_of_day_profile,
    interarrival_cv,
    peak_factor,
)


def test_bucket_counts_include_empty_buckets():
    assert bucket_counts(np.array([1.0, 2.0, 130.0]), 60).tolist() == [2, 0, 1]


def test_peak_factor_is_max_over_mean():
    assert peak_factor(np.array([1, 1, 4])) == pytest.approx(2.0)


def test_cv_is_zero_for_regular_and_above_one_for_bursts():
    assert interarrival_cv(np.arange(100.0)) == pytest.approx(0)
    bursty = np.concatenate([np.arange(50) * 0.01, 1000 + np.arange(50) * 0.01])
    assert interarrival_cv(bursty) > 1


def test_cv_of_poisson_is_about_one():
    ts = np.cumsum(np.random.default_rng(0).exponential(1.0, 50_000))
    assert interarrival_cv(ts) == pytest.approx(1, abs=0.05)


def test_hour_of_day_profile_averages_same_hours():
    # 48 hours: hour 5 of day carries 10 then 30 requests
    h = np.zeros(48)
    h[5], h[29] = 10, 30
    assert hour_of_day_profile(h)[5] == 20
    assert hour_of_day_profile(np.array([4.0]), first_hour=7)[7] == 4


def test_table_and_figure(tmp_path):
    src = {"a": np.array([0.0, 30.0, 90.0, 7300.0]), "b": np.arange(0.0, 7300.0, 100)}
    t = arrival_table(src)
    assert t["source"].to_list() == ["a", "b"]
    a = t.row(0, named=True)
    assert a["requests"] == 4 and a["span_h"] == 3 and a["peak_hour_factor"] == pytest.approx(3 / (4 / 3))
    plot_arrivals(src, tmp_path / "f.png")
    assert (tmp_path / "f.png").stat().st_size > 0

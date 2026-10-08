"""F3 step 6: think time Z on a few hand-made rows."""

import numpy as np
import polars as pl
import pytest

from workload.analysis.s6_think_time.adapters import pair_times, plot_think, think_table
from workload.analysis.s6_think_time.domain import keep_mask, summarize, think_times

# session a (given out of order): 10+5 → next at 25 (Z=10) → 25+5=30 → next at 100 (Z=70)
# session b: starts 0, takes 50 s, next at 20 → Z=-30 (overlap)
# session c: one request only → no pair
LF = pl.LazyFrame(
    {
        "session_id": ["a", "b", "a", "a", "b", "c", None],
        "ts": [100.0, 0.0, 10.0, 25.0, 20.0, 7.0, 1.0],
        "elapsed_s": [5.0, 50.0, 5.0, 5.0, 1.0, 1.0, 1.0],
    }
)


def test_think_times_only_pair_rows_of_the_same_session():
    turn = np.array([1, 2, 3, 1, 2, 1])
    ts = np.array([10.0, 25.0, 100.0, 0.0, 20.0, 7.0])
    el = np.array([5.0, 5.0, 5.0, 50.0, 1.0, 1.0])
    z, nt = think_times(turn, ts, el)
    assert z.tolist() == [10.0, 70.0, -30.0] and nt.tolist() == [2, 3, 2]


def test_keep_mask_drops_negative_and_over_one_hour_but_keeps_zero():
    z = np.array([-1.0, 0.0, 3600.0, 3600.1])
    assert keep_mask(z).tolist() == [False, True, True, False]


def test_summarize_counts_and_quantiles():
    s = summarize(np.array([-5.0, 10.0, 20.0, 30.0, 5000.0]))
    assert (s["pairs"], s["kept"], s["dropped_negative"], s["dropped_gap"]) == (5, 3, 1, 1)
    assert s["dropped_share"] == pytest.approx(0.4)
    assert s["z_median_s"] == 20.0 and s["z_p90_s"] == pytest.approx(28.0)
    assert np.isnan(summarize(np.array([-1.0]))["z_median_s"])


def test_pair_times_and_table_from_rows(tmp_path):
    z, nt = pair_times(LF)
    assert sorted(z.tolist()) == [-30.0, 10.0, 70.0]
    t = think_table(z, nt)
    assert t["group"].to_list() == ["all", "turn_2", "turn_3-5", "turn_6+"]
    allrow = t.row(0, named=True)
    assert allrow["pairs"] == 3 and allrow["kept"] == 2 and allrow["z_median_s"] == 40.0
    assert t.filter(pl.col("group") == "turn_6+")["pairs"][0] == 0
    plot_think(z, t, tmp_path / "f.png")
    assert (tmp_path / "f.png").stat().st_size > 0

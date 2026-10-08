"""F3 step 1: length tables and CDFs on a handful of rows."""

import numpy as np
import polars as pl
import pytest

from workload.analysis.s1_lengths.adapters import cdf, length_table, plot_cdf, plot_in_out
from workload.analysis.s1_lengths.domain import Reference, log_edges


def test_log_edges_cover_the_range_evenly_on_a_log_axis():
    e = log_edges(1, 1000, per_decade=2)
    assert e[0] == 1 and e[-1] == pytest.approx(1000) and len(e) == 7  # 3 decades × 2 + 1
    ratios = [b / a for a, b in zip(e, e[1:], strict=False)]
    assert all(r == pytest.approx(ratios[0]) for r in ratios)
    with pytest.raises(ValueError):
        log_edges(0, 10)


def test_cdf_is_the_share_at_or_below_each_edge():
    assert cdf(np.array([1, 2, 2, 10]), [1, 2, 5, 10]).tolist() == [0.25, 0.75, 0.75, 1.0]


LF = pl.LazyFrame(
    {
        "source": ["a"] * 4 + ["b"] * 2,
        "in_tok": [100, 200, 300, 400, 1000, 3000],
        "out_tok": [1, 2, 3, 4, 10, 30],
    }
)


def test_length_table_has_one_row_per_source_and_measure():
    t = length_table(LF)
    assert t.select("measure", "source").rows() == [
        ("in_tok", "a"),
        ("in_tok", "b"),
        ("out_tok", "a"),
        ("out_tok", "b"),
    ]
    a_in = t.row(0, named=True)
    assert a_in["requests"] == 4 and a_in["mean"] == 250 and a_in["max"] == 400
    assert {"p50", "p90", "p99", "p99.9"} <= set(t.columns)


def test_figures_are_written(tmp_path):
    ref = Reference("synthetic", 1000, 250)
    plot_cdf(LF, ref, tmp_path / "cdf.png")
    plot_in_out(LF, ref, tmp_path / "in_out.png")
    assert (tmp_path / "cdf.png").stat().st_size > 0 and (tmp_path / "in_out.png").stat().st_size > 0

"""engine_compare: pure helpers; duckdb and polars agree on a tiny parquet; spark only if installed."""

import polars as pl
import pytest
from script_loader import load_script

ec = load_script("analysis/engine_compare")


@pytest.fixture
def tiny(tmp_path):
    df = pl.DataFrame(
        {
            "ts": [0.0, 10.0, 59.0, 61.0, 61.5, 62.0, 3700.0, 3701.0],
            "source": ["a", "a", "a", "a", "b", "b", "b", "b"],
            "in_tok": [10, 20, 30, 40, 50, 60, 70, 80],
            "out_tok": [1, 2, 3, 4, 5, 6, 7, 8],
        }
    )
    p = tmp_path / "t.parquet"
    df.write_parquet(p)
    return str(p)


def test_q2_and_q3_result_shapes():
    assert ec.q2_result([("a", 10, 5, 4)])["a|peak_over_mean"] == pytest.approx(2.0)
    assert ec.q3_result([("a", 3, 90, 10)])["a|h03|prefill_share"] == pytest.approx(0.9)


def test_compare_flags_difference_and_missing():
    assert ec.compare({"x": 1.0}, {"x": 1.0 + 1e-9}) == []
    assert ec.compare({"x": 1.0}, {"x": 1.1})
    assert ec.compare({"x": 1.0}, {})


def test_polars_known_values(tiny):
    q2 = ec.run_polars("q2", tiny)
    assert q2["a|requests"] == 4 and q2["a|minutes"] == 2 and q2["a|peak_rpm"] == 3
    assert q2["b|minutes"] == 61  # minute 1 .. minute 61, empty ones counted
    assert ec.run_polars("q1", tiny)["a|in_tok|p50"] == pytest.approx(25.0)
    assert ec.run_polars("q3", tiny)["b|h01|prefill_share"] == pytest.approx(150 / 165)


def test_duckdb_matches_polars(tiny):
    pytest.importorskip("duckdb")
    for q in ec.QUERIES:
        assert ec.compare(ec.run_polars(q, tiny), ec.run_duckdb(q, tiny)) == []


def test_spark_matches_polars_when_available(tiny):
    why = ec.spark_unavailable()
    if why:
        pytest.skip(why)
    spark = ec.spark_session()
    for q in ec.QUERIES:
        assert ec.compare(ec.run_polars(q, tiny), ec.run_spark(q, tiny, spark)) == []

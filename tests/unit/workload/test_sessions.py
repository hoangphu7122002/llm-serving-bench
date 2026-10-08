"""F3 step 5: turn numbering, reusable prefix and the sessions table on a few hand-made rows."""

import numpy as np
import polars as pl
import pytest

from workload.analysis.s5_sessions.adapters import plot_sessions, sessions_table, with_turns
from workload.analysis.s5_sessions.domain import reusable_share, reusable_tokens, session_turns

# session a: 3 turns (given out of order) · session b: 1 turn
LF = pl.LazyFrame(
    {
        "session_id": ["a", "b", "a", "a", None],
        "ts": [30.0, 5.0, 10.0, 20.0, 1.0],
        "in_tok": [500, 40, 100, 300, 9],
        "out_tok": [50, 4, 20, 100, 9],
    }
)


def test_session_turns_orders_by_time_inside_each_session():
    order, turn = session_turns(np.array(["a", "b", "a", "a"]), np.array([30.0, 5.0, 10.0, 20.0]))
    assert order.tolist() == [2, 3, 0, 1]  # a@10, a@20, a@30, b@5
    assert turn.tolist() == [1, 2, 3, 1]


def test_reusable_is_previous_prompt_plus_output_capped_by_the_prompt():
    turn = np.array([1, 2, 3, 1, 2])
    in_tok = np.array([100, 300, 500, 40, 10])
    out_tok = np.array([20, 100, 50, 4, 1])
    r = reusable_tokens(turn, in_tok, out_tok)
    assert r.tolist() == [0, 120, 400, 0, 10]  # last: min(44, 10)
    assert reusable_share(r, in_tok) == pytest.approx(530 / 950)


def test_with_turns_drops_rows_without_session():
    df = with_turns(LF)
    assert df.height == 4
    assert df["turn"].to_list() == [1, 2, 3, 1]
    assert df["reusable"].to_list() == [0, 120, 400, 0]


def test_sessions_table_has_distribution_growth_and_overall(tmp_path):
    t = sessions_table(with_turns(LF))
    d = t.filter(pl.col("section") == "turns_per_session")
    assert d.select("turn", "sessions").rows() == [(1, 1), (3, 1)]
    assert d["cum_share"].to_list() == [0.5, 1.0]
    p = t.filter(pl.col("section") == "per_turn")
    assert p["turn"].to_list() == [1, 2, 3]
    assert p["requests"].to_list() == [2, 1, 1]
    o = t.filter(pl.col("section") == "overall")
    assert o["sessions"][0] == 2 and o["requests"][0] == 4
    assert o["reusable_share"][0] == pytest.approx(520 / 940)
    plot_sessions(t, tmp_path / "f.png")
    assert (tmp_path / "f.png").stat().st_size > 0

"""scripts/analysis/routing_compare.py (plan l40s-box-routing, 43b): per-replica split of each arm into
balance (request share, queue) and reuse (prefix hit). Pure helpers on rows + one end-to-end run on files."""

import json
import math

import polars as pl
import pytest
from script_loader import load_script

from shared.types import SLO

rc = load_script("analysis/routing_compare")
STD = SLO("standard", 1.0, 0.05, (("rag", 2.0),))


def rec(replica, t_send, ttft, cached=0, in_tok=100, klass="chat", status="ok", n=3, tpot=0.02):
    times = [t_send + ttft + i * tpot for i in range(n)]
    return {"replica": replica, "t_send": t_send, "token_times": times, "cached_tok": cached,
            "in_tok": in_tok, "klass": klass, "status": status}  # fmt: skip


def test_replica_split_share_hit_ttft_and_standard_per_replica():
    rows = [rec(0, 0, 0.2, cached=50), rec(0, 1, 0.4, cached=50), rec(1, 2, 3.0, cached=0)]
    rows.append(rec(1, 3, 1.5, klass="rag", cached=-1))  # rag: TTFT limit x2; cached -1 = not reported
    out = rc.replica_split(rows, STD, window_s=10.0)
    assert out[0]["share"] == pytest.approx(0.5) and out[1]["share"] == pytest.approx(0.5)
    assert out[0]["prefix_hit"] == pytest.approx(0.5)  # 100 / 200
    assert out[1]["prefix_hit"] == pytest.approx(0.0)  # only the reported request counts
    assert out[0]["standard"] == 1.0 and out[1]["standard"] == 0.5  # 3.0 s fails, rag 1.5 s passes
    assert out[0]["rate"] == pytest.approx(0.2) and out[0]["ttft_p50"] == pytest.approx(0.3)


def test_replica_split_is_empty_without_router_attribution():
    assert rc.replica_split([rec(-1, 0, 0.2), rec(-1, 1, 0.2)], STD, 10.0) == {}


def prom(t, replica, series, value):
    return {"t": t, "replica": replica, "series": series, "value": value, "error": ""}


def test_metrics_split_queue_depth_histogram_and_counters_inside_the_window():
    rows = [prom(t, 0, "sglang:num_queue_reqs", q) for t, q in ((90, 100), (100, 2), (105, 4), (110, 6))]
    rows += [
        prom(95, 0, "sglang:queue_time_seconds_sum", 1.0),
        prom(95, 0, "sglang:queue_time_seconds_count", 10),
    ]
    rows += [
        prom(110, 0, "sglang:queue_time_seconds_sum", 4.0),
        prom(110, 0, "sglang:queue_time_seconds_count", 20),
    ]
    rows += [prom(95, 0, "sglang:cached_tokens_total", 0), prom(110, 0, "sglang:cached_tokens_total", 30)]
    rows += [prom(95, 0, "sglang:prompt_tokens_total", 0), prom(110, 0, "sglang:prompt_tokens_total", 100)]
    rows += [prom(100, 1, "error", math.nan) | {"error": "ConnectError"}]
    out = rc.metrics_split(rows, (100.0, 110.0))
    assert out[0]["queue_depth"] == pytest.approx(4.0)  # 2, 4, 6: the sample before the window is out
    assert out[0]["queue_hist_s"] == pytest.approx(0.3)  # Δsum 3 / Δcount 10
    assert out[0]["hit_counters"] == pytest.approx(0.3)
    assert out[1] == {"queue_depth": None, "queue_hist_s": None, "hit_counters": None, "errors": 1}


def test_queue_wait_prefers_the_histogram_else_littles_law():
    assert rc.queue_wait({"queue_hist_s": 0.3, "queue_depth": 4.0}, rate=2.0) == pytest.approx(0.3)
    assert rc.queue_wait({"queue_hist_s": None, "queue_depth": 4.0}, rate=2.0) == pytest.approx(2.0)
    assert rc.queue_wait({"queue_hist_s": None, "queue_depth": None}, rate=2.0) is None
    assert rc.queue_wait({"queue_hist_s": None, "queue_depth": 4.0}, rate=None) is None


def test_balance_and_reuse_line():
    reps = {0: {"share": 0.6, "wait_s": 0.5, "n": 60, "cached": 40, "in_tok": 100},
            1: {"share": 0.4, "wait_s": 0.1, "n": 40, "cached": 20, "in_tok": 100}}  # fmt: skip
    b = rc.balance_reuse(reps)
    assert b["share_ratio"] == pytest.approx(1.5) and b["wait_spread_s"] == pytest.approx(0.4)
    assert b["prefix_hit"] == pytest.approx(0.3)  # 60 / 200 over both replicas
    assert rc.balance_reuse({}) == {"share_ratio": None, "wait_spread_s": None, "prefix_hit": None}
    # everything on one replica (sticky with few conversations): infinitely unbalanced, not unknown
    assert rc.balance_reuse({0: {"share": 1.0}, 1: {"share": 0.0}})["share_ratio"] == math.inf


def test_end_to_end_on_a_session_dir(tmp_path):
    lv = tmp_path / "validate-rr" / "levels"
    lv.mkdir(parents=True)
    att = {"strict": 0.8, "standard": 0.95, "relaxed": 0.99}
    info = {"users": 2700, "attainment": att, "n": 4, "n_failed": 0, "window_s": 10.0,
            "window_epoch": [100.0, 110.0], "prefix_hit": 0.25}  # fmt: skip
    (lv / "U=2700.json").write_text(json.dumps(info))
    pl.DataFrame([rec(0, 0, 0.2, cached=50), rec(1, 1, 0.3)]).write_parquet(lv / "U=2700.parquet")
    pl.DataFrame([prom(105, r, "sglang:num_queue_reqs", 2.0) for r in (0, 1, 2)]).write_parquet(
        lv / "metrics_U=2700.parquet"
    )
    (tmp_path / "validate-sglang-ca").mkdir()  # skipped arm: no levels → listed as not run
    arms = rc.collect(tmp_path, STD)
    reps = arms[0]["levels"][0]["replicas"]
    assert reps[2]["share"] == 0.0 and reps[2]["queue_depth"] == 2.0  # known from /metrics, sent nothing
    assert reps[0]["wait_s"] == pytest.approx(2.0 / 0.1)  # Little: depth 2 / (1 request / 10 s)
    md = rc.render(arms)
    assert "| rr | 2700 | 0.800 | 0.950 | 0.990 |" in md
    assert "sglang-ca" in md and "not run" in md
    assert "balance" in md.lower() and "reuse" in md.lower()

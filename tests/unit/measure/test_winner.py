"""Winner rule: largest passing C wins; ties go to the simpler config, then the lower TPOT."""

import json

import polars as pl

from cli.winner import pick
from measure.domain.winner import Level, engine_flags, passes, rank, reason


def L(v, c, ttft, tpot, cmd=""):
    return Level(v, c, ttft, tpot, cmd)


def test_limits_are_inclusive():
    assert passes(L("a", 1, 1000, 50))
    assert not passes(L("a", 1, 1000.1, 50))
    assert not passes(L("a", 1, 1000, 50.1))
    assert not passes(L("a", 1, None, None))


def test_highest_passing_c_wins_and_failing_levels_do_not_count():
    r = rank(
        [
            L("a", 4, 500, 30),
            L("a", 16, 900, 45),
            L("a", 32, 2000, 45),
            L("b", 4, 500, 30),
            L("b", 16, 900, 60),
            L("b", 32, 500, 20),  # passes, but C=16 failed: not capacity
        ]
    )
    assert [(x.variant, x.score) for x in r] == [("a", 16), ("b", 4)]


def test_score_is_monotone_pass_4_fail_8_pass_16_scores_4():
    r = rank([L("a", 16, 10, 10), L("a", 8, 5000, 10), L("a", 4, 10, 10)])  # input order must not matter
    assert r[0].score == 4 and r[0].tpot_p90_ms == 10


def test_tie_prefers_fewer_flags_then_lower_tpot():
    cmd2, cmd1 = "py -m s --port 1 --a 1 --b 2", "py -m s --port 2 --a 1"
    r = rank([L("x", 8, 1, 40, cmd2), L("y", 8, 1, 45, cmd1), L("z", 8, 1, 30, cmd1)])
    assert [x.variant for x in r] == ["z", "y", "x"]
    assert "lower tpot" in reason(r)
    assert "fewer engine flags" in reason(rank([L("x", 8, 1, 40, cmd2), L("y", 8, 1, 45, cmd1)]))


def test_variant_failing_everywhere_scores_zero_and_ranks_last():
    r = rank([L("bad", 1, 5000, 90), L("bad", 4, 5000, 90), L("ok", 1, 10, 10)])
    assert [(x.variant, x.score, x.tpot_p90_ms) for x in r] == [("ok", 1, 10), ("bad", 0, None)]


def test_all_fail_reason_and_missing_levels():
    r = rank([L("a", 1, 5000, 90), L("b", 1, None, None)])
    assert all(x.score == 0 for x in r)
    assert "no variant passed" in reason(r)
    assert rank([]) == []
    # variants measured at different C sets compare on what exists
    r = rank([L("a", 4, 1, 1), L("b", 4, 1, 1), L("b", 8, 1, 1)])
    assert r[0].variant == "b" and r[0].levels_measured == 2


def test_engine_flags_drop_per_run_flags_and_keep_values():
    cmd = "python -m sglang.launch_server --model-path /m --port 123 --chunked-prefill-size 512 --enable-x"
    assert engine_flags(cmd) == ["--chunked-prefill-size 512", "--enable-x"]


def test_cli_pick_writes_winner_json(tmp_path):
    rows = [
        {
            "variant": "a",
            "concurrency": 8,
            "ttft_p90_ms": 100.0,
            "tpot_p90_ms": 20.0,
            "engine_cmd": "p --port 1 --x 1",
        },
        {
            "variant": "b",
            "concurrency": 8,
            "ttft_p90_ms": 100.0,
            "tpot_p90_ms": 20.0,
            "engine_cmd": "p --port 2",
        },
        {
            "variant": "b",
            "concurrency": 16,
            "ttft_p90_ms": 9000.0,
            "tpot_p90_ms": 20.0,
            "engine_cmd": "p --port 2",
        },
    ]
    pl.DataFrame(rows).write_parquet(tmp_path / "probe.parquet")
    out = pick(tmp_path)
    saved = json.loads((tmp_path / "winner.json").read_text())
    assert saved["variant"] == out["variant"] == "b" and saved["score"] == 8
    assert saved["engine_flags"] == [] and "reason" in saved


def test_smallest_c_failing_scores_zero_and_unmeasured_c_is_skipped():
    assert rank([L("a", 1, 5000, 10), L("a", 4, 10, 10)])[0].score == 0
    assert rank([L("a", 1, 10, 10), L("a", 16, 10, 10)])[0].score == 16  # C=4 never measured: not a fail


def test_attainment_decides_when_the_probe_recorded_it():
    # p90 TTFT 1.3 s would fail the proxy, but RAG may take 2 s: 95 % of requests met their own limits
    lv = Level("a", 4, 1300, 40, att_standard=0.95)
    assert passes(lv)
    assert not passes(Level("a", 4, 500, 20, att_standard=0.80))


def test_a_failed_variant_never_passes():
    assert not passes(Level("a", 1, 10, 10, failed=True))


def test_when_no_variant_passes_the_highest_mean_attainment_wins_not_the_fewest_flags():
    # session #3b: even the baseline misses 90 % at C = 1 (long code prompts) → every score is 0
    base = [
        Level("triton", c, 900, 40, "--a 1", att_standard=a) for c, a in ((1, 0.87), (4, 0.84), (8, 0.66))
    ]
    tuned = [
        Level("mixed", c, 900, 40, "--a 1 --b 2 --c 3", att_standard=a)
        for c, a in ((1, 0.88), (4, 0.86), (8, 0.80))
    ]
    r = rank(base + tuned)
    assert [x.score for x in r] == [0, 0]
    assert r[0].variant == "mixed"  # more flags, but more requests inside the SLO
    assert "attainment" in reason(r)


def test_levels_with_too_few_requests_do_not_score():
    # run #3b: at C = 1 only 24-44 requests; eagle3 passed on 40/44 and "won" though worst at C >= 4
    att = {
        "eagle3": ((1, 44, 0.909), (4, 104, 0.51), (8, 108, 0.20)),
        "mixed": ((1, 25, 0.84), (4, 104, 0.85), (8, 108, 0.70)),
    }
    levels = [
        Level(v, c, 900, 40, "--a 1", att_standard=a, n=n) for v, rows in att.items() for c, n, a in rows
    ]
    assert rank(levels)[0].variant == "eagle3"  # without a threshold C = 1 decides
    ranking = rank(levels, min_requests=100)
    assert ranking[0].variant == "mixed" and ranking[0].mean_att == 0.775
    assert [r.score for r in ranking] == [0, 0]
    assert ranking[0].levels_measured == 3  # still reported, just not scored


def test_a_small_but_failed_level_still_counts_as_failure():
    lv = Level("a", 1, None, None, failed=True, n=0)
    assert rank([lv, Level("a", 4, 900, 40, att_standard=0.95, n=120)], min_requests=100)[0].score == 0

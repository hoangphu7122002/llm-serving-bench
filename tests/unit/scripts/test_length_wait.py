"""length_wait: buckets, pending-long flag, group TTFT/miss, prefix hit by bucket, render."""

import numpy as np
from script_loader import load_script

lw = load_script("analysis/length_wait")


def test_bucket_edges():
    got = [lw.bucket(x) for x in (0, 999, 1000, 2999, 3000, 8000)]
    assert got == ["<1k", "<1k", "1-3k", "1-3k", ">=3k", ">=3k"]


def test_pending_long_excludes_self_and_short_prefills():
    t_send = np.array([0.0, 1.0, 1.5, 5.0])
    t_first = np.array([3.0, 1.2, 2.0, 5.1])
    in_tok = np.array([4000, 500, 500, 500])
    # r1, r2 arrive while the 4000-token r0 waits; r0 itself and r3 (r0 done) do not
    assert lw.pending_long(t_send, t_first, in_tok).tolist() == [False, True, True, False]


def test_summarize_groups_miss_and_hit():
    t_send = np.array([0.0, 1.0, 1.5, 5.0])
    t_first = np.array([3.0, 1.2, 2.0, 5.1])
    in_tok = np.array([4000, 500, 500, 2000])
    s = lw.summarize(t_send, t_first, in_tok, ["chat"] * 4, np.array([0, 100, -1, 1000]))
    wait = {g["group"]: g for g in s["wait"]}
    assert wait["<1k"]["n"] == 2 and wait["1-3k"]["n"] == 1 and wait[">=3k"]["n"] == 1
    assert wait[">=3k"]["miss"] == 1.0  # TTFT 3.0 s > 1.0 s standard chat limit
    assert wait["pending >=3k"]["n"] == 2 and wait["pending >=3k"]["miss"] == 0.0
    hit = {h["group"]: h for h in s["hit"]}
    assert hit["<1k"]["n"] == 1 and hit["<1k"]["hit"] == 100 / 500  # the -1 (not reported) is skipped
    assert hit["1-3k"]["hit"] == 0.5 and hit["all"]["n"] == 3


def test_empty_group_has_none_and_render_lists_missing_runs():
    s = lw.summarize(np.array([0.0]), np.array([0.1]), np.array([500]), ["chat"], np.array([-1]))
    assert s["wait"][2]["n"] == 0 and s["wait"][2]["p50"] is None
    assert s["hit"][0]["hit"] is None
    md = lw.render([], [{"id": "32a", "reason": "run directory not found"}])
    assert "Recompute:" in md and "| 32a | run directory not found |" in md


def test_answers_section_says_cannot_compute_when_files_missing(tmp_path):
    (tmp_path / "20261024-0000_session32a_x" / "validate" / "levels").mkdir(parents=True)
    st = lw.answers_status(tmp_path)
    assert st["32a"].startswith("no answers.parquet") and st["32b"].startswith("run directory not found")
    md = lw.render([], [], st)
    assert "Answer identity (plan 0.3)" in md and "CANNOT be computed" in md

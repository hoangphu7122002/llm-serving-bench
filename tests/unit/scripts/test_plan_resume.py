"""Resume after a preemption (Modal restarts the same input): which steps to skip, which levels are on disk,
how much of the cost cap is left, and that a finished run or a new launch never counts as a restart."""

import json

import pytest
from script_loader import load_script

steps = load_script("ops/plan_steps")


# ---- steps.txt -------------------------------------------------------------------------------------------
def test_steps_ok_takes_the_last_line_of_each_step():
    text = "\n".join(
        [
            "record ok 24 s",
            "validate killed at its time bound 3600 s",
            "probe failed (exit 1) 4 s",
            "probe ok 30 s",  # a later run of the step wins
            "winner ok 2 s",
            "winner skipped (deadline) 0 s",
            "resume restart=1 left_min=22",  # the resume marker is not a step
            "",
        ]
    )
    assert steps.steps_ok(text) == ["record", "probe"]


def test_resume_skip_leaves_out_final_steps_and_steps_not_in_the_plan():
    text = "record ok 1 s\nvalidate ok 900 s\nreport ok 3 s\nold-step ok 1 s\n"
    skip = steps.resume_skip(text, ["record", "validate", "report", "push"], ["report", "push"])
    assert skip == ["record", "validate"]  # report / push always run again (they read the final state)


# ---- levels on disk --------------------------------------------------------------------------------------
def _level(d, stem, info, parquet=True):
    if parquet:
        (d / f"{stem}.parquet").write_bytes(b"PAR1")
    if info is not None:
        (d / f"{stem}.json").write_text(info if isinstance(info, str) else json.dumps(info))


def test_complete_levels_reads_only_finished_single_seed_levels(tmp_path):
    d = tmp_path / "levels"
    d.mkdir()
    _level(d, "U=800", {"users": 800, "attainment": {"standard": 0.97, "relaxed": 1.0}, "n": 10})
    _level(d, "U=1600", None)  # parquet written, json not yet: killed mid-level → measured again
    _level(d, "U=2000", '{"users": 2000, "attain')  # truncated json
    _level(d, "U=3200", {"users": 3200, "attainment": {"standard": 0.5}}, parquet=False)  # no data file
    _level(d, "U=900", {"users": 900, "attainment": {"standard": 0.9}, "seed": 2})  # a seeded sample
    _level(d, "confirm_U=800", {"users": 800, "attainment": {"standard": 0.95}, "seed": 1})
    _level(d, "rep1_U=800", {"users": 800, "attainment": {"standard": 0.95}, "seed": 1})
    assert steps.complete_levels(d) == {800: {"standard": 0.97, "relaxed": 1.0}}
    assert steps.complete_levels(tmp_path / "missing") == {}


# ---- the cost cap across restarts -------------------------------------------------------------------------
def test_first_entry_starts_the_clock_and_a_restart_keeps_it():
    first = steps.resume_state(None, "L1", now=1000.0, hours=1.0)
    assert first == {
        "launch_id": "L1",
        "first_start": 1000.0,
        "hours": 1.0,
        "restarts": 0,
        "restarted_at": [],
    }
    again = steps.resume_state(first, "L1", now=1720.0, hours=1.0)
    assert again["first_start"] == 1000.0 and again["restarts"] == 1 and again["restarted_at"] == [1720.0]
    twice = steps.resume_state(again, "L1", now=2000.0, hours=1.0)
    assert twice["restarts"] == 2 and twice["restarted_at"] == [1720.0, 2000.0]
    assert steps.resume_deadline(twice) == 1000.0 + 3600  # never moved by a restart


def test_a_new_launch_with_the_same_id_is_not_a_restart():
    old = steps.resume_state(None, "L1", now=1000.0, hours=1.0)
    new = steps.resume_state(
        old, "L2", now=9000.0, hours=2.0
    )  # `cli.py session --id <same>`: a manual resume
    assert new == {"launch_id": "L2", "first_start": 9000.0, "hours": 2.0, "restarts": 0, "restarted_at": []}


@pytest.mark.parametrize(("now", "left"), [(1000.0, 60.0), (2320.0, 38.0), (4600.0, 0.0), (9999.0, 0.0)])
def test_minutes_left_is_the_cap_minus_wall_time_since_the_first_start(now, left):
    st = steps.resume_state(None, "L", now=1000.0, hours=1.0)
    assert steps.resume_left_min(st, now) == left


# ---- resume-init: the whole decision, as run_plan.sh sees it ----------------------------------------------
def _init(d, launch="L", now=1000.0, hours=1.0):
    return steps.resume_init(
        d, launch, hours, ["record", "validate", "report", "push"], ["report", "push"], now
    )


def test_resume_init_first_entry_writes_the_state_and_skips_nothing(tmp_path):
    out = _init(tmp_path)
    assert out["BENCH_RESUMED"] == "0" and out["BENCH_RESTARTS"] == "0" and out["RESUME_SKIP"] == ""
    assert out["SESSION_DEADLINE"] == "4600" and out["RESUME_ALREADY_DONE"] == "0"
    assert json.loads((tmp_path / "resume.json").read_text())["first_start"] == 1000.0


def test_resume_init_after_a_preemption_skips_ok_steps_and_lists_levels(tmp_path):
    _init(tmp_path)
    (tmp_path / "steps.txt").write_text("record ok 24 s\n")  # preempted 12 min into validate
    lv = tmp_path / "validate" / "levels"
    lv.mkdir(parents=True)
    _level(lv, "U=800", {"users": 800, "attainment": {"standard": 0.97}})
    _level(lv, "U=1600", None)
    out = _init(tmp_path, now=1000.0 + 38 * 60)
    assert out["BENCH_RESUMED"] == "1" and out["BENCH_RESTARTS"] == "1"
    assert out["RESUME_SKIP"] == "record" and out["RESUME_LEVELS"] == "800"
    assert out["SESSION_DEADLINE"] == "4600" and out["RESUME_LEFT_MIN"] == "22"
    again = _init(tmp_path, now=1000.0 + 50 * 60)  # preempted again: idempotent, counted
    assert again["BENCH_RESTARTS"] == "2" and again["SESSION_DEADLINE"] == "4600"


def test_resume_init_on_a_finished_run_changes_nothing(tmp_path):
    _init(tmp_path)
    (tmp_path / "DONE").touch()
    before = (tmp_path / "resume.json").read_text()
    out = _init(tmp_path, now=2000.0)
    assert out["RESUME_ALREADY_DONE"] == "1"
    assert (tmp_path / "resume.json").read_text() == before  # not counted as a restart


def test_resume_init_cli_prints_shell(tmp_path, capsys):
    steps.main(
        [
            "resume-init", "--session-dir", str(tmp_path), "--launch-id", "L", "--hours", "1",
            "--steps", "record validate report push", "--final-steps", "report push",
        ]
    )  # fmt: skip
    out = capsys.readouterr().out
    assert "BENCH_RESUMED=0" in out and "SESSION_DEADLINE=" in out and "RESUME_SKIP=''" in out

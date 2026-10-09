"""Session report: tables and verdicts from a GPU session directory (results/session3/<id>/)."""

import json

import polars as pl

from report.adapters import build_report
from report.domain import capacity_rows, md_table, validation_verdict

CAP = {
    "z_mean_s": 351.5,
    "z_median_s": 103.0,
    "tiers": [
        {"tier": "standard", "c_max": 4, "r_mean_s": 4.0, "users_mean_z": 355.5, "users_median_z": 107.0},
        {"tier": "strict", "c_max": 0, "r_mean_s": None, "users_mean_z": 0.0, "users_median_z": 0.0},
    ],
}


def test_capacity_rows_one_per_config_and_tier_in_file_order():
    rows = capacity_rows({"baseline": CAP, "best": CAP})
    assert [(r["config"], r["tier"]) for r in rows] == [
        ("baseline", "standard"),
        ("baseline", "strict"),
        ("best", "standard"),
        ("best", "strict"),
    ]
    assert rows[0]["users"] == 356 and rows[1]["r_mean_s"] is None


def test_validation_verdict_against_the_pass_ratio():
    assert validation_verdict({"standard": 0.93}).startswith("holds")
    assert validation_verdict({"standard": 0.71}).startswith("does not hold")
    assert validation_verdict({}) == "not measured"


def test_md_table_renders_none_as_dash():
    assert md_table(["a", "b"], [[1, None]]) == "| a | b |\n|---|---|\n| 1 | – |"


def test_report_from_a_partial_session_marks_missing_steps(tmp_path):
    (tmp_path / "probe").mkdir()
    pl.DataFrame(
        {
            "variant": ["x", "x"],
            "concurrency": [1, 4],
            "status": ["ok", "ok"],
            "n": [10, 20],
            "ttft_p90_ms": [500.0, 900.0],
            "tpot_p50_ms": [33.0, 40.0],
            "tpot_p90_ms": [35.0, 50.0],
            "itl_p99_ms": [40.0, 120.0],
            "stall_pct": [0.0, 1.0],
            "att_standard": [1.0, 0.9],
        }
    ).write_parquet(tmp_path / "probe" / "probe.parquet")
    (tmp_path / "capacity-baseline").mkdir()
    (tmp_path / "capacity-baseline" / "capacity.json").write_text(json.dumps(CAP))
    out = build_report(tmp_path)
    text = out.read_text()
    assert "## Probe" in text and "| x | 4 |" in text
    assert "## Capacity" in text and "| baseline | standard | 4 |" in text
    assert "Quality (F7): not run" in text and "Validation: not run" in text
    assert (out.parent / "fig_probe.png").stat().st_size > 0


def test_a_failed_quality_step_says_not_measured_with_the_exception_line(tmp_path):
    err = (
        "EngineError('engine exited:\\n  File x\\nValueError: no GPU memory for the KV cache"
        "\\nkill_process_tree')"
    )
    (tmp_path / "quality.json").write_text(json.dumps({"ok": False, "error": err, "within_noise": False}))
    text = build_report(tmp_path).read_text()
    assert "not measured — the step failed: ValueError: no GPU memory for the KV cache" in text
    assert "NOT within noise" not in text


def test_cache_rows_percentiles_and_prefix_hit():
    from report.domain import cache_rows

    level = {"users": 180, "n": 400, "attainment": {"standard": 0.934}, "prefix_hit": 0.71234}
    rows = cache_rows({"cache-on": {"level": level, "ttft_s": [0.1, 0.2, 0.3], "ttft_followup_s": [0.1]}})
    assert rows == [
        {
            "run": "cache-on",
            "users": 180,
            "n": 400,
            "att_standard": 0.934,
            "ttft_p50_ms": 200,
            "ttft_p90_ms": 280,
            "followup_ttft_p50_ms": 100,
            "prefix_hit": 0.712,
        }
    ]


def test_session4_report_shows_preflight_gate_and_cache_runs(tmp_path):
    from report.domain import gate_rows

    (tmp_path / "preflight.json").write_text(
        json.dumps({"int4_ok": False, "hicache_ok": True, "generate_ok": True, "errors": ["int4: OOM\nmore"]})
    )
    (tmp_path / "report").mkdir()
    (tmp_path / "report" / "quality.md").write_text(
        "# Quality pack\n\n| label | x |\n|---|---|\n| bf16 | 1 |\n"
    )
    gate = {
        "bf16": {"pass": True, "reasons": ["reference"]},
        "fp8": {"pass": False, "reasons": ["needle 1 < 2"]},
    }
    (tmp_path / "quality_gate.json").write_text(json.dumps(gate))
    lv = tmp_path / "cache-off" / "levels"
    lv.mkdir(parents=True)
    (lv / "U=50.json").write_text(json.dumps({"users": 50, "n": 9, "attainment": {"standard": 0.5}}))
    text = build_report(tmp_path).read_text()
    assert "| int4_ok | False |" in text and "- int4: OOM" in text
    assert "## Quality pack" in text and "| bf16 | 1 |" in text and "| fp8 | FAIL | needle 1 < 2 |" in text
    assert "| cache-off | 50 | 9 | 0.5 |" in text
    assert gate_rows({"x": {"pass": True, "reasons": []}}) == [["x", "PASS", "all thresholds met"]]

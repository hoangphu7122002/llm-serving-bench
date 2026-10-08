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

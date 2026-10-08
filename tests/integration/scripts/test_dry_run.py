"""Dry run of the whole session chain on the fake engine: probe → winner.json → capacity summary."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from script_loader import load_script

ROOT = Path(__file__).parents[3]


def test_dry_run_produces_probe_winner_and_capacity(tmp_path):
    watch = load_script("vendors/lightning/gpu_session_watch")
    env = watch.write_dry_run_configs(tmp_path / "cfg")
    session = tmp_path / "session"
    p = subprocess.run(
        ["bash", str(ROOT / "scripts" / "session3" / "run_all.sh")],
        env={
            **os.environ,
            **env,
            "DRY": "1",
            "SESSION_DIR": str(session),
            "SESSION_LOG": str(tmp_path / "s.log"),
            "PYTHON_CMD": sys.executable,
        },
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert p.returncode == 0, p.stdout + p.stderr
    assert (session / "DONE").exists() and not (session / "FAILED").exists()
    assert (session / "probe" / "probe.parquet").exists()
    winner = json.loads((session / "probe" / "winner.json").read_text())
    assert winner["variant"] == "fast"  # same score as "slow", lower TPOT
    best = yaml_load(session / "configs" / "capacity-best.yaml")
    assert best["engine_args"]["decode-s"] == "0.002"  # winner → F8 config
    assert (session / "configs" / "best.env").read_text() == "export SESSION3_DRY_MARK=1\n"
    for run in ("capacity-baseline", "capacity-best"):
        cap = json.loads((session / run / "capacity.json").read_text())
        assert cap["tiers"][0]["c_max"] > 0
    assert (tmp_path / "s.log").exists()
    # F7 (fake engine serves logprobs; bf16 vs FP8 engines side by side) and validation also ran
    q = json.loads((session / "quality.json").read_text())
    assert q["within_noise"] and q["kl"]["compared"] > 0 and q["noise"]["mean_kl"] == 0
    assert (session / "best.txt").read_text().strip() == "capacity-best-fp8"
    assert (session / "capacity-best-fp8" / "capacity.json").exists()
    assert (session / "validate" / "summary.parquet").exists()


def test_deadline_skips_fp8_capacity_and_validation(tmp_path):
    watch = load_script("vendors/lightning/gpu_session_watch")
    env = watch.write_dry_run_configs(tmp_path / "cfg")
    session = tmp_path / "session"
    p = subprocess.run(
        ["bash", str(ROOT / "scripts" / "session3" / "run_all.sh")],
        env={
            **os.environ,
            **env,
            "DRY": "1",
            "SESSION_DIR": str(session),
            "SESSION_LOG": str(tmp_path / "s.log"),
            "PYTHON_CMD": sys.executable,
            "SESSION_DEADLINE": str(int(time.time()) + 60),  # 1 min left: neither step fits
        },
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert p.returncode == 0, p.stdout + p.stderr
    assert (session / "DONE").exists()
    assert "capacity-best-fp8 skipped:" in p.stdout and "validation skipped" in p.stdout
    assert (session / "best.txt").read_text().strip() == "capacity-best"
    assert not (session / "capacity-best-fp8").exists() and not (session / "validate").exists()
    assert not (session / ".done" / "06_validate").exists()  # a resume with more time can still run it


def test_failing_quality_step_does_not_stop_the_session(tmp_path):
    watch = load_script("vendors/lightning/gpu_session_watch")
    env = watch.write_dry_run_configs(tmp_path / "cfg")
    session = tmp_path / "session"
    p = subprocess.run(
        ["bash", str(ROOT / "scripts" / "session3" / "run_all.sh")],
        env={
            **os.environ,
            **env,
            "DRY": "1",
            "SESSION_DIR": str(session),
            "SESSION_LOG": str(tmp_path / "s.log"),
            "PYTHON_CMD": sys.executable,
            "QUALITY_PROMPTS_FILE": str(tmp_path / "missing.txt"),  # forces F7 to fail
        },
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert p.returncode == 0, p.stdout + p.stderr
    assert (session / "DONE").exists()
    q = json.loads((session / "quality.json").read_text())
    assert q["ok"] is False and "FileNotFoundError" in q["error"]
    assert (session / "best.txt").read_text().strip() == "capacity-best"  # FP8 off
    assert not (session / "capacity-best-fp8").exists()
    assert (session / "capacity-best" / "capacity.json").exists() and (session / "validate").exists()


def test_a_failing_step_writes_the_failed_marker(tmp_path):
    session = tmp_path / "session"
    p = subprocess.run(
        ["bash", str(ROOT / "scripts" / "session3" / "run_all.sh")],
        env={
            **os.environ,
            "DRY": "1",
            "SESSION_DIR": str(session),
            "SESSION_LOG": str(tmp_path / "s.log"),
            "PYTHON_CMD": sys.executable,
            "PROBE_EXP": str(tmp_path / "missing.yaml"),
        },
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert p.returncode != 0
    assert "step=02_probe" in (session / "FAILED").read_text() and not (session / "DONE").exists()


def test_a_single_step_runs_alone_and_is_skipped_on_rerun(tmp_path):
    """03_winner on a fixture probe.parquet: no engine, no earlier steps."""
    import polars as pl

    watch = load_script("vendors/lightning/gpu_session_watch")
    env = watch.write_dry_run_configs(tmp_path / "cfg")
    session = tmp_path / "session"
    (session / "probe").mkdir(parents=True)
    row = {"concurrency": 4, "ttft_p90_ms": 100.0, "tpot_p90_ms": 20.0, "engine_cmd": "x --port 1"}
    pl.DataFrame(
        [
            {**row, "variant": "slow", "tpot_p90_ms": 40.0},
            {**row, "variant": "fast", "tpot_p90_ms": 10.0},
        ]
    ).write_parquet(session / "probe" / "probe.parquet")
    step = ["bash", str(ROOT / "scripts" / "session3" / "03_winner.sh")]
    run_env = {**os.environ, **env, "SESSION_DIR": str(session), "PYTHON_CMD": sys.executable}
    p = subprocess.run(step, env=run_env, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stdout + p.stderr
    assert json.loads((session / "probe" / "winner.json").read_text())["variant"] == "fast"
    for f in ("capacity-best.yaml", "capacity-best-fp8.yaml", "f7.json", "best.env"):
        assert (session / "configs" / f).exists()
    (session / "probe" / "winner.json").unlink()
    again = subprocess.run(step, env=run_env, capture_output=True, text=True, timeout=120)
    assert again.returncode == 0 and "skip 03_winner" in again.stdout
    assert not (session / "probe" / "winner.json").exists()  # resume: finished step is not redone


def yaml_load(path):
    import yaml

    return yaml.safe_load(path.read_text())

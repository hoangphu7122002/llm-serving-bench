"""Dry run of the whole session chain on the fake engine: probe → winner.json → capacity summary."""

import json
import os
import subprocess
import sys
from pathlib import Path

from script_loader import load_script

ROOT = Path(__file__).parents[3]


def test_dry_run_produces_probe_winner_and_capacity(tmp_path):
    watch = load_script("gpu_session_watch")
    env = watch.write_dry_run_configs(tmp_path / "cfg")
    session = tmp_path / "session"
    p = subprocess.run(
        ["bash", str(ROOT / "scripts" / "gpu_session.sh")],
        env={
            **os.environ,
            **env,
            "DRY_RUN": "1",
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
    assert (session / "configs" / "best.env").read_text() == "export DRY=1\n"
    for run in ("capacity-baseline", "capacity-best"):
        cap = json.loads((session / run / "capacity.json").read_text())
        assert cap["tiers"][0]["c_max"] > 0
    assert (tmp_path / "s.log").exists()


def test_a_failing_step_writes_the_failed_marker(tmp_path):
    session = tmp_path / "session"
    p = subprocess.run(
        ["bash", str(ROOT / "scripts" / "gpu_session.sh")],
        env={
            **os.environ,
            "DRY_RUN": "1",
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
    assert "step=probe" in (session / "FAILED").read_text() and not (session / "DONE").exists()


def yaml_load(path):
    import yaml

    return yaml.safe_load(path.read_text())

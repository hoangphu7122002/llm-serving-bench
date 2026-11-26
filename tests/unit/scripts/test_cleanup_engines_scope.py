"""cleanup_engines (scripts/ops/steps/_lib.sh) kills only this session's engines, never a pattern box-wide.

2026-11-27, shared L40S box: `pkill -f "vllm.entrypoints|VLLM::"` in cleanup_engines killed law-rag's vLLM
servers on GPU1. kill_own now picks processes by SESSION_ID in /proc/<pid>/environ (Linux only; run on the box).
"""

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

LIB = Path(__file__).parents[3] / "scripts" / "ops" / "steps" / "_lib.sh"
pytestmark = pytest.mark.skipif(not Path("/proc/self/environ").exists(), reason="needs Linux /proc")


def _fake_engine(session_id: str | None) -> subprocess.Popen:
    env = {k: v for k, v in os.environ.items() if k != "SESSION_ID"}
    if session_id:
        env["SESSION_ID"] = session_id
    # argv carries the pattern cleanup_engines looks for, like a real `python -m vllm.entrypoints...`
    code = "import time; time.sleep(60)  # vllm.entrypoints.openai.api_server"
    return subprocess.Popen([sys.executable, "-c", code], env=env)


def _cleanup(session_id: str) -> str:
    sh = f'DRY=0; log() {{ echo "$*"; }}; source "{LIB}"; log() {{ echo "$*"; }}; cleanup_engines'
    env = {**os.environ, "SESSION_ID": session_id, "SESSION_DIR": "/tmp", "DRY": "0", "PLAN": "t"}
    return subprocess.run(["bash", "-c", sh], env=env, capture_output=True, text=True, timeout=30).stdout


def test_cleanup_kills_its_own_engine_and_spares_every_other_users():
    ours, theirs, unset = _fake_engine("run-ours"), _fake_engine("run-other"), _fake_engine(None)
    try:
        time.sleep(0.5)
        out = _cleanup("run-ours")
        time.sleep(0.5)
        assert ours.poll() is not None, out
        assert theirs.poll() is None and unset.poll() is None, out
    finally:
        for p in (ours, theirs, unset):
            p.kill()


def test_cleanup_without_a_session_id_kills_nothing():
    other = _fake_engine(None)
    try:
        time.sleep(0.5)
        _cleanup("")
        time.sleep(0.5)
        assert other.poll() is None
    finally:
        other.kill()


def test_no_step_script_pattern_kills_box_wide():
    lib = LIB.read_text()
    body = lib[lib.index("cleanup_engines() {") :]
    assert "pkill" not in body.split("\n}\n", 1)[0]

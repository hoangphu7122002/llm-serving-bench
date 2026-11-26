"""_lib.sh engine_python <kind>: ENGINE_PYTHON_<KIND> (Modal bakes both venvs into its image) beats staging;
without it the Studio path is unchanged (SGLang keeps a preset ENGINE_PYTHON)."""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parents[3]


def engine_python(tmp_path: Path, kind: str, **env: str) -> subprocess.CompletedProcess:
    script = (
        f'source scripts/ops/steps/_lib.sh; engine_python {kind}; echo "PY=$ENGINE_PYTHON GPU=$BENCH_GPU"'
    )
    base = {k: v for k, v in os.environ.items() if not k.startswith("ENGINE_PYTHON")}
    return subprocess.run(
        ["bash", "-c", script],
        cwd=ROOT,
        env={
            **base,
            "PLAN": "validate-vllm-triton",
            "SESSION_DIR": str(tmp_path / "s"),
            "PYTHON_CMD": sys.executable,
            "ARCHIVE_HOME": str(tmp_path),
            "HOME": str(tmp_path),  # no ~/cache/<engine>-venv.tar.zst: staging would fail
            **env,
        },
        capture_output=True,
        text=True,
    )


def fake_python(tmp_path: Path, name: str) -> str:
    p = tmp_path / name
    p.write_text("#!/bin/sh\n")
    p.chmod(0o755)
    return str(p)


def test_each_kind_gets_its_own_python_even_when_a_default_is_set(tmp_path):
    sg, vl = fake_python(tmp_path, "sg"), fake_python(tmp_path, "vl")
    env = {"ENGINE_PYTHON": sg, "ENGINE_PYTHON_SGLANG": sg, "ENGINE_PYTHON_VLLM": vl, "BENCH_GPU": "L40S"}
    assert engine_python(tmp_path, "vllm", **env).stdout.strip() == f"PY={vl} GPU=L40S"
    assert engine_python(tmp_path, "sglang", **env).stdout.strip() == f"PY={sg} GPU=L40S"


def test_override_that_is_not_executable_stops_the_step(tmp_path):
    p = engine_python(tmp_path, "vllm", ENGINE_PYTHON_VLLM=str(tmp_path / "missing"))
    assert p.returncode == 1 and "ENGINE_PYTHON_VLLM" in p.stdout


def test_studio_path_unchanged_without_overrides(tmp_path):
    sg = fake_python(tmp_path, "sg")
    assert engine_python(tmp_path, "sglang", ENGINE_PYTHON=sg).stdout.startswith(f"PY={sg} ")
    p = engine_python(tmp_path, "vllm")  # no archive on this machine → FATAL, as before
    assert p.returncode == 1 and "no vllm venv" in p.stdout

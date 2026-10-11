"""scripts/vendors/modal/app.py with `modal` stubbed: engine venvs, caches, check command."""

import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

HERE = Path(__file__).parents[3] / "scripts" / "vendors" / "modal"


@pytest.fixture()
def app(monkeypatch):
    stub = MagicMock()
    stub.is_local.return_value = True
    monkeypatch.setitem(sys.modules, "modal", stub)
    spec = importlib.util.spec_from_file_location("modal_app_under_test", HERE / "app.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_each_engine_kind_has_its_own_venv_and_env_var(app):
    assert app.ENGINE_PYTHONS == {"sglang": "/opt/sglang/bin/python", "vllm": "/opt/vllm/bin/python"}
    for kind, py in app.ENGINE_PYTHONS.items():  # _lib.sh engine_python reads ENGINE_PYTHON_<KIND>
        assert app.IMAGE_ENV[f"ENGINE_PYTHON_{kind.upper()}"] == py
    assert app.IMAGE_ENV["ENGINE_PYTHON"] == app.SGLANG_PY  # default stays SGLang


def test_compile_caches_live_on_the_cache_volume(app):
    for key in ("FLASHINFER_WORKSPACE_BASE", "TRITON_CACHE_DIR", "VLLM_CACHE_ROOT"):
        assert app.IMAGE_ENV[key].startswith(app.CACHE_DIR + "/")
    assert app.CACHE_DIR in app.GPU_VOLUMES and app.CACHE_DIR not in app.VOLUMES


def test_check_command_default_is_sglang_only(app):
    sg, vl = app._check_cmd("sglang"), app._check_cmd("vllm")
    assert "sglang" in sg and "/opt/vllm" not in sg
    assert "/opt/vllm/bin/python" in vl and "linear-backend" in vl and "sglang.launch_server" not in vl
    assert app._check_cmd("all") == f"{sg}; {vl}"


def test_requirements_pin_the_studio_engine_versions():
    req = (HERE / "vllm-requirements.txt").read_text().splitlines()
    assert "vllm==0.30.0" in req and "torch==2.13.0" in req and "flashinfer-python==0.6.18.post1" in req


def test_earlier_runs_are_mounted_without_their_heavy_files(app):
    # validate-vllm-triton reads VALIDATE_FROM = results/runs/<earlier run>/ (capacity-best, configs/)
    gitignore = (HERE.parents[2] / ".gitignore").read_text()
    for pattern in ("*.answers.parquet", "*.canary.jsonl", "*.server.log", "levels/*.parquet", "quality/raw"):
        assert pattern in gitignore and any(pattern in h for h in app.HEAVY_RUN_FILES)
    assert not any("capacity" in h or h.endswith(".json") or h.endswith(".yaml") for h in app.HEAVY_RUN_FILES)

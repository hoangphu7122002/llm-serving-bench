"""Modal image / check for vLLM PD (note 19): nixl pinned in the vLLM venv as vLLM 0.30.0 pins it, and the
check verb proves it imports (the gate before plans pd-debug-vllm / two-l4-pd-vllm). `modal` stubbed."""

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
    spec = importlib.util.spec_from_file_location("modal_app_pd_vllm", HERE / "app.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_vllm_check_import_tests_nixl_and_greps_the_pd_flags(app):
    cmd = app._check_cmd("vllm")
    assert "from nixl._api import nixl_agent" in cmd and "vllm nixl ok" in cmd and "vllm nixl MISSING" in cmd
    assert "kv-transfer-config" in cmd and "enforce-eager" in cmd
    assert "nixl" not in app._check_cmd("sglang")  # the SGLang check is unchanged


def test_nixl_is_pinned_in_the_vllm_venv_like_vllm_0_30_0_pins_it():
    req = [
        x for x in (HERE / "vllm-requirements.txt").read_text().splitlines() if x and not x.startswith("#")
    ]
    assert {"nixl==1.4.1", "nixl-cu12==1.4.1", "nixl-cu13==1.4.1"} <= set(req) and "vllm==0.30.0" in req

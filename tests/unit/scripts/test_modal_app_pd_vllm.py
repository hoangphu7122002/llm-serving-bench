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
    assert "from mooncake.engine import TransferEngine" in cmd and "vllm mooncake ok" in cmd
    assert "vllm nixl" not in app._check_cmd("sglang")  # the SGLang check has its own nixl line (note 18)


def test_nixl_is_pinned_in_the_vllm_venv_like_vllm_0_30_0_pins_it():
    req = [
        x for x in (HERE / "vllm-requirements.txt").read_text().splitlines() if x and not x.startswith("#")
    ]
    assert {"nixl==1.4.1", "nixl-cu12==1.4.1", "nixl-cu13==1.4.1"} <= set(req) and "vllm==0.30.0" in req


def test_mooncake_is_in_the_vllm_venv_as_the_cuda13_build_and_checked():
    text = (HERE / "vllm-requirements.txt").read_text()
    req = [x for x in text.splitlines() if x and not x.startswith("#")]
    assert "mooncake-transfer-engine-cuda13==0.3.13.post1" in req
    assert not any(r.startswith("mooncake-transfer-engine==") for r in req)  # CUDA 12 build: libcudart.so.12

"""Engine launch commands from presets, and a real start → ready → stop cycle with a fake engine."""

import sys
from pathlib import Path

import pytest

from measure.adapters.engine import Engine, EngineError, build_command

PY = "/venv/bin/python"


def test_sglang_command_has_model_host_port_then_preset_and_override_flags():
    preset = {"kind": "sglang", "args": {"attention-backend": "triton", "chunked-prefill-size": 4096}}
    cmd = build_command(
        preset,
        python=PY,
        model_path="/m/qwen3-4b",
        port=30000,
        overrides={"kv-cache-dtype": "fp8_e4m3", "chunked-prefill-size": 1024},
    )
    assert cmd[:3] == [PY, "-m", "sglang.launch_server"]
    assert cmd[3:9] == ["--model-path", "/m/qwen3-4b", "--host", "127.0.0.1", "--port", "30000"]
    flags = " ".join(cmd[9:])
    assert "--attention-backend triton" in flags and "--kv-cache-dtype fp8_e4m3" in flags
    assert "--chunked-prefill-size 1024" in flags and "4096" not in flags  # experiment overrides preset


def test_boolean_flags_are_bare_and_false_or_null_flags_are_dropped():
    preset = {"kind": "sglang", "args": {"disable-radix-cache": True, "enable-mixed-chunk": False, "x": None}}
    cmd = build_command(preset, python=PY, model_path="/m", port=1)
    assert "--disable-radix-cache" in cmd and "--enable-mixed-chunk" not in cmd and "--x" not in cmd


def test_list_values_become_one_flag_with_several_arguments():
    cmd = build_command(
        {"kind": "sglang", "args": {"lora-paths": ["a=/x", "b=/y"]}}, python=PY, model_path="/m", port=1
    )
    i = cmd.index("--lora-paths")
    assert cmd[i + 1 : i + 3] == ["a=/x", "b=/y"]


def test_vllm_uses_its_openai_server_entry_point():
    cmd = build_command({"kind": "vllm", "args": {}}, python=PY, model_path="/m", port=8000)
    assert cmd[:5] == [PY, "-m", "vllm.entrypoints.openai.api_server", "--model", "/m"]


FAKE_ENGINE = Path(__file__).parents[2] / "fakes" / "fake_engine.py"


def test_engine_starts_becomes_ready_and_stops(tmp_path):
    preset = {
        "kind": "custom",
        "health": "/health",
        "command": [sys.executable, str(FAKE_ENGINE), "--port", "{port}", "--delay", "0.3"],
    }
    eng = Engine(preset, python=sys.executable, model_path="-", port=0, log_path=tmp_path / "server.log")
    with eng:
        eng.wait_ready(timeout_s=10)
        assert eng.base_url.startswith("http://127.0.0.1:")
    assert eng.process.poll() is not None  # stopped


def test_engine_that_dies_reports_the_log_tail(tmp_path):
    preset = {
        "kind": "custom",
        "health": "/health",
        "command": [sys.executable, "-c", "import sys; print('boom'); sys.exit(3)"],
    }
    eng = Engine(preset, python=sys.executable, model_path="-", port=0, log_path=tmp_path / "server.log")
    with eng, pytest.raises(EngineError, match="boom"):
        eng.wait_ready(timeout_s=10)


def test_engine_puts_its_python_venv_bin_first_on_path(tmp_path):
    preset = {"kind": "custom", "command": ["true"]}
    eng = Engine(
        preset, python="/opt/venvs/sglang/bin/python", model_path="-", port=1, log_path=tmp_path / "l"
    )
    assert eng.env["PATH"].split(":")[0] == "/opt/venvs/sglang/bin"

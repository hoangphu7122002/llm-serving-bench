"""The shipped engine presets (config/engines/*.yaml) build the command they are documented to build."""

from pathlib import Path

import yaml

from measure.adapters.engine import build_command

ENGINES = Path(__file__).parents[3] / "config" / "engines"


def _preset(name: str) -> dict:
    return yaml.safe_load((ENGINES / f"{name}.yaml").read_text())


def test_vllm_default_serves_fp8_kv_as_model_default_with_cache_report():
    cmd = build_command(
        _preset("vllm-default"),
        python="/v/bin/python",
        model_path="/m/q",
        port=8000,
        overrides={"max-num-batched-tokens": 256},
    )
    assert cmd[:5] == ["/v/bin/python", "-m", "vllm.entrypoints.openai.api_server", "--model", "/m/q"]
    flags = " ".join(cmd[5:])
    assert "--served-model-name default" in flags  # the client sends model "default"
    assert "--kv-cache-dtype fp8_e4m3" in flags and "--max-num-batched-tokens 256" in flags
    assert "--enable-prompt-tokens-details" in cmd and "--enable-prefix-caching" in cmd
    assert "--max-model-len 32768" in flags and "--gpu-memory-utilization 0.9" in flags
    assert not any(
        f.startswith(("--attention-backend", "--sampling-backend", "--enable-mixed-chunk")) for f in cmd
    )


def test_sglang_default_is_unchanged():
    cmd = build_command(_preset("sglang-default"), python="/v/bin/python", model_path="/m/q", port=1)
    assert cmd[2] == "sglang.launch_server" and "--attention-backend" in cmd and "vllm" not in " ".join(cmd)

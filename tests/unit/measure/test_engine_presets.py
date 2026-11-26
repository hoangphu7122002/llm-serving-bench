"""The shipped engine presets (configs/engines/*.yaml) build the command they are documented to build."""

from pathlib import Path

import yaml

from measure.adapters.engine import Engine, build_command, llm_api_options

ENGINES = Path(__file__).parents[3] / "configs" / "engines"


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


def test_trtllm_default_mirrors_the_vllm_baseline_and_writes_its_llm_api_options(tmp_path):
    """Note 22: trtllm-serve takes the model positionally, flags keep underscores, nested settings go to a
    YAML file (--extra_llm_api_options) next to the server log."""
    preset = _preset("trtllm-default")
    cmd = build_command(
        preset, python="/t/bin/python", model_path="/m/q", port=8000, options_path="/r/o.yaml"
    )
    assert cmd[:5] == ["/t/bin/python", "-m", "tensorrt_llm.commands.serve", "serve", "/m/q"]
    flags = " ".join(cmd[5:])
    assert "--served_model_name default" in flags and "--max_num_tokens 256" in flags
    assert "--max_seq_len 32768" in flags and cmd[-2:] == ["--extra_llm_api_options", "/r/o.yaml"]
    assert "--port 8000" in flags and "--llm_api_options" not in flags  # the dict never becomes a flag
    opts = llm_api_options(preset)
    assert opts["kv_cache_config"]["dtype"] == "fp8" and opts["kv_cache_config"]["enable_block_reuse"] is True
    assert opts["enable_chunked_prefill"] is True
    eng = Engine(preset, "/t/bin/python", "/m/q", 1234, tmp_path / "validate" / "server.log")
    assert eng.options_path == tmp_path / "validate" / "server.trtllm-options.yaml"
    assert str(eng.options_path) in eng.command


def test_trtllm_engine_args_override_flags_and_deep_merge_options():
    preset = _preset("trtllm-default")
    over = {
        "max_num_tokens": 512,
        "llm_api_options": {"kv_cache_config": {"free_gpu_memory_fraction": 0.8, "dtype": None}},
    }
    cmd = build_command(preset, python="p", model_path="m", port=1, overrides=over)
    assert "--max_num_tokens 512" in " ".join(cmd) and "--max_num_tokens 256" not in " ".join(cmd)
    kv = llm_api_options(preset, over)["kv_cache_config"]
    assert kv["free_gpu_memory_fraction"] == 0.8 and "dtype" not in kv and kv["enable_block_reuse"] is True
    assert llm_api_options(_preset("vllm-default"), over) == {}  # other kinds have none


def test_trtllm_without_options_passes_no_options_file():
    cmd = build_command({"kind": "trtllm", "args": {"max_num_tokens": 8}}, "p", "m", 1)
    assert "--extra_llm_api_options" not in cmd and cmd[-2:] == ["--max_num_tokens", "8"]


def test_vllm_embedding_probe_variant_builds_a_pooling_server_without_prefix_cache():
    root = Path(__file__).parents[3]
    exp = yaml.safe_load((root / "configs/experiments/embed-capacity-vllm.yaml").read_text())
    (args,) = exp["variants"].values()
    cmd = build_command(
        _preset("vllm-default"), python="/v/bin/python", model_path="/m/e", port=8000, overrides=args
    )
    flags = " ".join(cmd)
    assert "--runner pooling --convert embed" in flags and "--kv-cache-dtype auto" in flags
    assert "--no-enable-prefix-caching" in cmd and "--enable-prefix-caching" not in cmd
    assert "--enable-prompt-tokens-details" not in cmd and "--served-model-name default" in flags


def test_free_port_stays_below_the_signed_16_bit_limit_dynamo_needs():
    # Dynamo reads its worker ports (P + 1 .. P + 22) as signed 16-bit numbers; agg-rr failed on 39295 (31b)
    from measure.adapters.engine import _free_port

    for _ in range(50):
        assert 20000 <= _free_port() <= 32700

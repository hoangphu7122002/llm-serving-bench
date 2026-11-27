"""Box vLLM KV-offload check (plans l40s-box-vllm-offload-{base,native,lmcache,nopc}, sessions 42c-42f):
the L4 host-offload runs (32a / 32b, 33a / 33b; one seed) scaled to the shared L40S box's RAM. Contract: one
config (the box vLLM parity config of 40e) with the same capped GPU pool in every arm, arms differ only in the
offload / prefix-cache flags, the load of the L4 runs at U 520 with 3 seeds, the host tier >= 4x the GPU pool
inside the box's RAM budget. Nothing runs."""

import json
from pathlib import Path

import pytest
from script_loader import load_script

steps = load_script("ops/plan_steps")
STEPS_DIR = Path(steps.__file__).parent / "steps"
ARMS = {"base": "42c", "native": "42d", "lmcache": "42e", "nopc": "42f"}
PLANS = {arm: steps.load_plan(f"l40s-box-vllm-offload-{arm}") for arm in ARMS}
KV_BYTES = 73_728  # Qwen3-4B FP8 KV per token (configs/kv_reuse.yaml)
BLOCK = 16  # vLLM block size (tokens)
GPU_TOKENS = 40_000  # the capped GPU pool, same as the SGLang box HiCache twins


def flags(arm):
    return json.loads(PLANS[arm]["params"]["VALIDATE_ENGINE_ARGS"])


def test_the_base_arm_is_the_box_vllm_parity_config_with_a_capped_gpu_pool():
    parity = steps.load_plan("l40s-box-parity-vllm")["params"]
    assert flags("base") == {**json.loads(parity["VALIDATE_ENGINE_ARGS"]), "num-gpu-blocks-override": 2500}
    assert flags("base")["num-gpu-blocks-override"] * BLOCK == GPU_TOKENS
    for plan in PLANS.values():
        p = plan["params"]
        assert p["VALIDATE_ENGINE"] == parity["VALIDATE_ENGINE"] == "vllm-default"
        assert p["VALIDATE_FROM"] == parity["VALIDATE_FROM"]


def test_the_arms_differ_only_in_offload_or_prefix_cache_flags():
    base = flags("base")
    assert flags("native") == {**base, "kv-offloading-size": 11, "kv-offloading-backend": "native"}
    assert flags("lmcache") == {**base, "kv-offloading-size": 11, "kv-offloading-backend": "lmcache"}
    # the vendor setup: no GPU prefix cache (the preset's explicit `enable-prefix-caching: true` must go too)
    assert flags("nopc") == {**base, "enable-prefix-caching": False, "no-enable-prefix-caching": True}
    same = ("VALIDATE_REPEATS", "VALIDATE_WARMUP_S", "VALIDATION_MEASURE_S", "VALIDATE_TELEMETRY")
    for key in same:
        assert len({plan["params"][key] for plan in PLANS.values()}) == 1, key
    assert {a: PLANS[a]["session_no"] for a in ARMS} == ARMS


def test_the_load_is_the_l4_offload_stream_at_u520_three_seeds_20_minute_warmup():
    l4 = steps.load_plan("one-l4-vllm-offload-hi-64")["params"]  # 33b: U 520, seed 1, 20 min warm-up
    rep = json.loads(PLANS["native"]["params"]["VALIDATE_REPEATS"])
    assert rep == {"levels": [520], "seeds": [1, 2, 3]}
    assert json.loads(l4["VALIDATE_REPEATS"]) == {"levels": [520], "seeds": [1]}  # its seed is in ours
    assert float(PLANS["native"]["params"]["VALIDATE_WARMUP_S"]) == float(l4["VALIDATE_WARMUP_S"]) == 1200
    assert float(PLANS["native"]["params"]["VALIDATION_MEASURE_S"]) == 600
    steps.repeat_settings(rep)


@pytest.mark.parametrize("arm", ["native", "lmcache"])
def test_the_host_tier_is_4x_the_gpu_pool_inside_the_box_ram(arm):
    host_tok = flags(arm)["kv-offloading-size"] * 2**30 / KV_BYTES  # vLLM: GiB (32b log: "64 GiB")
    assert host_tok / GPU_TOKENS >= 4.0
    # host tier + vLLM (~10 GiB) + load generator (~2 GiB) inside the plan's budget; law-rag keeps 24 GB
    assert flags(arm)["kv-offloading-size"] + 10 + 2 <= PLANS[arm]["memory_gb"] + 1 <= 25


def test_only_the_arms_with_a_host_tier_state_a_ram_budget():
    assert PLANS["native"]["memory_gb"] == PLANS["lmcache"]["memory_gb"] == 24
    assert "memory_gb" not in PLANS["base"] and "memory_gb" not in PLANS["nopc"]


@pytest.mark.parametrize("arm", sorted(ARMS))
def test_each_part_fits_its_cap_and_never_pushes(arm):
    plan = PLANS[arm]
    assert plan["deadline_guard"] and plan["time_cap_h"] <= 3.0
    assert plan["steps"] == ["record", "validate", "report"] and "push" not in plan["final_steps"]
    # vLLM cold start ~10 min + 3 seeds x (20 + 10 min + ~1 min tail) + report, before the deadline margin
    assert 10 * 60 + 3 * 31 * 60 + 2 * 60 + plan["margin_s"] <= plan["time_cap_h"] * 3600


def test_telemetry_records_ram_without_the_noise_gate():
    from measure.telemetry import telemetry_settings

    t = telemetry_settings(json.loads(PLANS["native"]["params"]["VALIDATE_TELEMETRY"]))
    assert t["noise_gate"] is False  # nvidia-smi sees law-rag's GPU 1; the box guard judges interference


def test_record_reads_the_vllm_flags_and_versions_and_needs_lmcache_only_for_its_arm():
    sh = (STEPS_DIR / "record.sh").read_text()
    needles = ("vllm-help.txt", "vllm-versions.txt", "--help=all", "num-gpu-blocks-override")
    needles += ("kv-offloading-size", "kv-offloading-backend", "no-enable-prefix-caching", "import lmcache")
    for needle in needles:
        assert needle in sh, needle

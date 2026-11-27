"""Box HiCache check (plans l40s-box-hicache-radix 42a / l40s-box-hicache-12 42b): the L4 HiCache twins
(29a / 29b) scaled to the shared L40S box's RAM. Contract: same load and seeds as the L4 runs, a capped GPU
pool, a host pool >= 4x that pool inside the box's RAM budget, the twins differ only in the HiCache flags.
Nothing runs."""

import json
from pathlib import Path

from script_loader import load_script

steps = load_script("ops/plan_steps")
STEPS_DIR = Path(steps.__file__).parent / "steps"
RADIX, HIC = steps.load_plan("l40s-box-hicache-radix"), steps.load_plan("l40s-box-hicache-12")
L4_RADIX, L4_HIC = steps.load_plan("one-l4-hicache-radix"), steps.load_plan("one-l4-hicache-64")
KV_BYTES = 73_728  # Qwen3-4B FP8 KV per token (configs/kv_reuse.yaml)
L4_GPU_TOKENS = 199_770  # the L4 pool of 29a / 29b (configs/kv_reuse.yaml gpu_tok)
HICACHE_FLAGS = {
    "enable-hierarchical-cache": True,
    "hicache-size": 12,
    "hicache-write-policy": "write_through",
}
SAME = ("VALIDATE_FROM", "VALIDATE_REPEATS", "VALIDATE_WARMUP_S", "VALIDATION_MEASURE_S")
SAME += ("VALIDATE_TELEMETRY",)


def flags(plan):
    return json.loads(plan["params"]["VALIDATE_ENGINE_ARGS"])


def test_the_twins_differ_only_in_the_hicache_flags_and_the_ram_budget():
    assert flags(HIC) == {**flags(RADIX), **HICACHE_FLAGS}
    for key in SAME:
        assert RADIX["params"][key] == HIC["params"][key]
    assert RADIX["steps"] == HIC["steps"] == ["record", "validate", "report"]
    assert (RADIX["session_no"], HIC["session_no"]) == ("42a", "42b")
    assert "memory_gb" not in RADIX and HIC["memory_gb"] == 24


def test_the_engine_is_the_box_parity_config_plus_the_cache_report_and_a_pool_cap():
    parity = json.loads(steps.load_plan("l40s-box-parity")["params"]["VALIDATE_ENGINE_ARGS"])
    assert flags(RADIX) == {**parity, "enable-cache-report": True, "max-total-tokens": 40_000}
    assert RADIX["params"]["VALIDATE_FROM"] == steps.load_plan("l40s-box-parity")["params"]["VALIDATE_FROM"]


def test_the_load_is_the_l4_stream_at_u520_three_seeds_20_minute_warmup():
    rep = json.loads(HIC["params"]["VALIDATE_REPEATS"])
    l4 = json.loads(L4_HIC["params"]["VALIDATE_REPEATS"])
    assert rep == {"levels": [520], "seeds": [1, 2, 3]}
    assert 520 in l4["levels"] and rep["seeds"] == l4["seeds"]  # same users + seeds = same request stream
    assert float(HIC["params"]["VALIDATE_WARMUP_S"]) == float(L4_HIC["params"]["VALIDATE_WARMUP_S"]) == 1200
    assert float(HIC["params"]["VALIDATION_MEASURE_S"]) == 600
    steps.repeat_settings(rep)


def test_host_pool_keeps_the_l4_ratio_inside_the_box_ram():
    gpu_tok = flags(HIC)["max-total-tokens"]
    # SGLang GB = 1e9 B (29b log: "868056 tokens, 64.00 GB")
    host_tok = flags(HIC)["hicache-size"] * 1e9 / KV_BYTES
    l4_ratio = flags(L4_HIC)["hicache-size"] * 1e9 / KV_BYTES / L4_GPU_TOKENS
    assert 4.0 <= host_tok / gpu_tok <= l4_ratio
    # RAM: pinned pool + engine (~10 GiB, 29b runbook) + load generator (~2 GiB) inside the plan's cap and the
    # law-rag budget (>= 24 GB stay available on a 62 GB box)
    pinned_gib = flags(HIC)["hicache-size"] * 1e9 / 2**30
    assert pinned_gib + 10 + 2 <= HIC["memory_gb"] + 0.5
    assert HIC["memory_gb"] <= 24


def test_each_part_fits_its_cap_and_never_pushes():
    for plan in (RADIX, HIC):
        assert plan["deadline_guard"] and plan["time_cap_h"] <= 3.0
        assert "push" not in plan["steps"] + plan["final_steps"]
        # engine start + 3 seeds x (20 + 10 min + ~1 min tail) + report, before the deadline margin
        assert 4 * 60 + 3 * 31 * 60 + 2 * 60 + plan["margin_s"] <= plan["time_cap_h"] * 3600


def test_telemetry_records_ram_without_the_noise_gate():
    from measure.telemetry import telemetry_settings

    t = telemetry_settings(json.loads(HIC["params"]["VALIDATE_TELEMETRY"]))
    assert t["noise_gate"] is False  # nvidia-smi sees law-rag's GPU 1; the box guard judges interference


def test_record_checks_the_pool_cap_and_hicache_flags_before_any_engine_starts():
    sh = (STEPS_DIR / "record.sh").read_text()
    for flag in ("max-total-tokens", "enable-hierarchical-cache", "hicache-size", "hicache-write-policy"):
        assert flag in sh

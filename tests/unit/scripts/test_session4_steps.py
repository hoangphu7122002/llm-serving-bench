"""Session 4 builders: quality label of a variant, preflight drops, who may win, winner and cache configs."""

import pytest
from script_loader import load_script

s4 = load_script("session4_steps")

LABELS = {
    "bf16": {},
    "fp8": {"_model": "qwen3-4b-fp8", "kv-cache-dtype": "fp8_e4m3"},
    "int4": {"_model": "qwen3-4b-w4a16"},
    "int4-kvfp8": {"_model": "qwen3-4b-w4a16", "kv-cache-dtype": "fp8_e4m3"},
    "bf16-noise": {"attention-backend": "triton"},
}
INT4 = {"_model": "qwen3-4b-w4a16"}
KV = {"kv-cache-dtype": "fp8_e4m3"}
PROBE = {
    "engine_args": {"attention-backend": "flashinfer", "enable-mixed-chunk": True},
    "variants": {
        "bf16": {},
        "fp8-chunk256": {"_model": "qwen3-4b-fp8", **KV, "chunked-prefill-size": 256},
        "int4": dict(INT4),
        "int4-kvfp8-fcfs": {**INT4, **KV, "schedule-policy": "fcfs", "_env": {"X": "1"}},
        "bf16-kvfp8": dict(KV),  # no quality label measures bf16 weights + FP8 KV
        "bf16-t07": {"_sampling": {"temperature": 0.7}, "_concurrency": [8]},
    },
}


def test_a_variant_maps_to_the_label_with_the_same_weights_and_kv_dtype():
    v = PROBE["variants"]
    assert s4.label_for(v["bf16"], LABELS, noise="bf16-noise") == "bf16"  # never the noise label
    assert s4.label_for(v["fp8-chunk256"], LABELS) == "fp8"  # chunking does not change the numbers
    assert s4.label_for(v["int4"], LABELS) == "int4"
    assert s4.label_for(v["int4-kvfp8-fcfs"], LABELS) == "int4-kvfp8"
    assert s4.label_for(v["bf16-kvfp8"], LABELS) is None


def test_only_variants_whose_label_passed_may_win_and_check_variants_never():
    gate = {"fp8": {"pass": True}, "int4": {"pass": False}, "int4-kvfp8": {"pass": True}}
    ok = s4.allowed_variants(PROBE["variants"], LABELS, "bf16", "bf16-noise", gate)
    assert ok == ["bf16", "fp8-chunk256", "int4-kvfp8-fcfs"]
    # no gate (quality step failed): only the reference weights
    assert s4.allowed_variants(PROBE["variants"], LABELS, "bf16", "bf16-noise", None) == ["bf16"]


def test_int4_variants_and_labels_are_dropped_when_the_int4_engine_failed_the_preflight():
    engines = {"int4": INT4, "hicache": {"enable-hierarchical-cache": True}}
    bad = s4.failed_models({"int4_ok": False, "hicache_ok": True}, engines)
    assert bad == {"qwen3-4b-w4a16"}
    kept, dropped = s4.drop_failed(PROBE["variants"], bad)
    assert dropped == ["int4", "int4-kvfp8-fcfs"] and "fp8-chunk256" in kept
    assert s4.failed_models({"int4_ok": True}, engines) == set()


def test_best_config_takes_base_flags_winner_flags_weights_and_env():
    template = {
        "name": "g4-capacity-best",
        "model": "qwen3-4b",
        "engine_args": {},
        "sampling": {"temperature": 0},
    }
    exp, env = s4.best_config("int4-kvfp8-fcfs", PROBE, template)
    assert exp["model"] == "qwen3-4b-w4a16" and exp["sampling"] == {"temperature": 0}
    assert exp["engine_args"] == {
        "attention-backend": "flashinfer",
        "enable-mixed-chunk": True,
        "kv-cache-dtype": "fp8_e4m3",
        "schedule-policy": "fcfs",
    }
    assert env == {"X": "1"}
    with pytest.raises(KeyError):
        s4.best_config("nope", PROBE, template)


def test_cache_configs_are_three_fixed_steady_state_levels_at_the_same_u():
    best = {"name": "b", "model": "qwen3-4b-fp8", "engine": "sglang-default", "sampling": {"temperature": 0},
            "engine_args": {"kv-cache-dtype": "fp8_e4m3"}}  # fmt: skip
    on = {"name": "on", "model": "qwen3-4b", "engine_args": {"enable-cache-report": True},
          "search": {"warmup_s": 300, "measure_s": 600}}  # fmt: skip
    off = {**on, "engine_args": {"enable-cache-report": True, "disable-radix-cache": True}}
    cfgs = s4.cache_configs(best, {"on": on, "off": off}, users=180, hicache_ok=True)
    assert list(cfgs) == ["cache-on", "cache-off", "cache-hicache"]
    for exp in cfgs.values():
        assert exp["model"] == "qwen3-4b-fp8" and exp["engine_args"]["kv-cache-dtype"] == "fp8_e4m3"
        search = exp["search"]
        assert (
            search["start"] == search["max_users"] == 180 and search["fixed"] and search["stationary_start"]
        )
        assert search["measure_s"] == 600 and search["warmup_s"] == 300
    assert cfgs["cache-off"]["engine_args"]["disable-radix-cache"] is True
    assert "disable-radix-cache" not in cfgs["cache-hicache"]["engine_args"]
    assert cfgs["cache-hicache"]["engine_args"]["enable-hierarchical-cache"] is True
    assert list(s4.cache_configs(best, {"on": on, "off": off}, 180, hicache_ok=False)) == [
        "cache-on",
        "cache-off",
    ]


def test_standard_users_from_capacity_json():
    cap = {"tiers": [{"tier": "strict", "c_max": 0, "users_mean_z": 0}, {"tier": "standard", "c_max": 5,
           "users_mean_z": 301.6}]}  # fmt: skip
    assert s4.standard_users(cap) == 302
    assert s4.standard_users(None) is None
    cap["tiers"][1]["c_max"] = 0
    assert s4.standard_users(cap) is None  # nothing passed: the step falls back to session 3's U


def test_missing_flags_and_deadline():
    assert s4.missing_flags(
        "--kv-cache-dtype X --hicache-size N", ["kv-cache-dtype", "enable-hierarchical-cache"]
    ) == ["enable-hierarchical-cache"]
    assert s4.deadline_for(None, 30) is None and s4.deadline_for(10_000.0, 30) == 8200.0

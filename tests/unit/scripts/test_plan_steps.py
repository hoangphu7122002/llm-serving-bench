"""Plan-step builders: backends configs / validation / FP8 gate; quant-cache labels, drops, winners, cache."""

from pathlib import Path

import pytest
from script_loader import load_script

steps = load_script("ops/plan_steps")

PROBE = {
    "engine_args": {"mem-fraction-static": 0.8},
    "variants": {
        "triton-pytorch": {},
        "fi-chunk": {"attention-backend": "flashinfer", "chunked-prefill-size": 512, "_env": {"X": "a b"}},
    },
}
TEMPLATE = {
    "name": "t",
    "model": "qwen3-4b",
    "engine": "sglang-default",
    "engine_args": {},
    "search": {"start": 4},
}


def test_best_config_takes_winner_args_and_env():
    cfg = steps.build_configs({"variant": "fi-chunk"}, PROBE, TEMPLATE)
    assert cfg["capacity-best"]["engine_args"] == {
        "mem-fraction-static": 0.8,
        "attention-backend": "flashinfer",
        "chunked-prefill-size": 512,
    }
    assert "_env" not in cfg["capacity-best"]["engine_args"]
    assert steps.env_lines(cfg["env"]) == "export X='a b'\n"


def test_fp8_config_and_f7_engines_share_the_gpu():
    cfg = steps.build_configs({"variant": "fi-chunk"}, PROBE, TEMPLATE)
    fp8 = cfg["capacity-best-fp8"]
    assert fp8["model"] == "qwen3-4b-fp8" and fp8["engine_args"]["kv-cache-dtype"] == "fp8_e4m3"
    f7 = cfg["f7"]
    assert f7["model_ref"] == {"model": "qwen3-4b"} and f7["model_cand"] == {"model": "qwen3-4b-fp8"}
    assert f7["reference"]["mem-fraction-static"] == f7["candidate"]["mem-fraction-static"] == 0.42
    assert "kv-cache-dtype" not in f7["reference"]


def test_f7_drops_speculative_decoding_but_capacity_keeps_it():
    probe = {
        "variants": {
            "eagle": {
                "attention-backend": "flashinfer",
                "speculative-algorithm": "EAGLE3",
                "speculative-num-steps": 3,
            }
        }
    }
    cfg = steps.build_configs({"variant": "eagle"}, probe, TEMPLATE)
    for side in ("reference", "candidate"):
        assert not any(k.startswith("speculative-") for k in cfg["f7"][side])
        assert cfg["f7"][side]["attention-backend"] == "flashinfer"
    assert cfg["capacity-best"]["engine_args"]["speculative-algorithm"] == "EAGLE3"


def test_unknown_winner_is_an_error():
    import pytest

    with pytest.raises(KeyError):
        steps.build_configs({"variant": "nope"}, PROBE, TEMPLATE)


def test_validation_runs_once_at_the_predicted_u():
    cap = {"tiers": [{"tier": "strict", "users_mean_z": 5.0}, {"tier": "standard", "users_mean_z": 123.6}]}
    exp, u = steps.build_validation({"name": "b", "search": {"start": 4, "min_requests": 300}}, cap)
    assert u == [124] and exp["search"]["levels"] == [124]
    assert exp["search"]["start"] == exp["search"]["max_users"] == 124
    assert "min_requests" not in exp["search"] and exp["name"] == "b-validate"
    assert exp["search"]["fixed"] and exp["search"]["stationary_start"]  # one level, steady-state start


def test_fp8_gate_uses_the_noise_verdict():
    same = {"compared": 100, "matched": 100, "top1_agree": 1.0, "mean_kl": 0.001}
    worse = {"compared": 100, "matched": 80, "top1_agree": 0.8, "mean_kl": 0.2}
    assert steps.quality_verdict(same, same)["within_noise"]
    assert not steps.quality_verdict(worse, same)["within_noise"]


def test_skip_decision_before_the_deadline():
    now, need = 1_000.0, 25
    assert steps.skip_reason(now, None, need) is None  # no deadline: always run
    assert steps.skip_reason(now, now + 31 * 60, need) is None  # 31 min ≥ 25 + 5 margin
    why = steps.skip_reason(now, now + 29 * 60, need)
    assert why == "skipped: 29 min left, needs ~25 (+5 margin)"
    assert steps.skip_reason(now, now - 60, need).startswith("skipped: 0 min left")  # already past


def test_validation_u_is_clamped_only_when_asked():
    cap = {"tiers": [{"tier": "standard", "users_mean_z": 3500.0}]}
    assert steps.build_validation({"name": "b"}, cap)[1] == [3500]
    exp, u = steps.build_validation({"name": "b"}, cap, measure_s=1, max_users=8)
    assert u == [8] and exp["search"]["measure_s"] == 1


def test_validation_at_several_given_levels_in_one_engine_start():
    """Session #4: Little's U = 498 failed standard (0.76) → bracket the real capacity below it."""
    cap = {"tiers": [{"tier": "standard", "users_mean_z": 498.0}]}
    exp, levels = steps.build_validation({"name": "b"}, cap, users=[450, 300, 375, 300])
    assert levels == [300, 375, 450] and exp["search"]["levels"] == [300, 375, 450]
    assert exp["search"]["start"] == 300 and exp["search"]["max_users"] == 450 and exp["search"]["fixed"]
    assert steps.build_validation({"name": "b"}, cap, users=[300, 450], max_users=8)[1] == [8]


class _Engine:
    exited = []

    def __init__(self, name, fail_ready=False):
        self.name, self.fail_ready, self.base_url = name, fail_ready, "http://x"

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        _Engine.exited.append(self.name)

    def wait_ready(self, timeout):
        if self.fail_ready:
            raise RuntimeError("CUDA out of memory")


def test_quality_failure_is_soft_records_it_and_kills_both_engines(tmp_path, monkeypatch):
    _Engine.exited = []
    monkeypatch.setattr(steps, "_engine_f7", lambda d, name, *a, **k: _Engine(name, fail_ready=name == "fp8"))
    f7 = {"model_ref": {}, "model_cand": {}, "reference": {}, "candidate": {}, "env": {}}
    prompts = tmp_path / "p.txt"
    prompts.write_text("hi\n")
    r = steps.run_quality_soft(f7, tmp_path, n_prompts=1, prompts_file=prompts)
    assert r["ok"] is False and "out of memory" in r["error"] and r["within_noise"] is False
    assert sorted(_Engine.exited) == ["bf16", "fp8"]
    saved = __import__("json").loads((tmp_path / "quality.json").read_text())
    assert saved["ok"] is False and not steps.fp8_ok(tmp_path / "quality.json")


def test_fp8_ok_reads_the_verdict_and_missing_means_off(tmp_path):
    import json

    q = tmp_path / "quality.json"
    assert steps.fp8_ok(q) is False
    q.write_text(json.dumps({"ok": True, "within_noise": True}))
    assert steps.fp8_ok(q) is True
    q.write_text("not json")
    import pytest

    with pytest.raises(ValueError):
        steps.fp8_ok(q)  # the CLI turns this into a loud warning + exit 2


def test_f7_engines_get_one_gpu_each_when_two_are_visible():
    f7 = steps.build_configs({"variant": "fi-chunk"}, PROBE, TEMPLATE)["f7"]
    same = steps.f7_placement(f7, "")
    assert same[0]["mem-fraction-static"] == 0.42 and "CUDA_VISIBLE_DEVICES" not in same[2]
    ref, cand, ref_env, cand_env = steps.f7_placement(f7, "0,1")
    assert "mem-fraction-static" not in ref and "mem-fraction-static" not in cand  # engine default
    assert cand["kv-cache-dtype"] == "fp8_e4m3"
    assert (ref_env["CUDA_VISIBLE_DEVICES"], cand_env["CUDA_VISIBLE_DEVICES"]) == ("0", "1")


def test_noise_floor_is_a_bf16_variant_with_the_other_attention_kernel():
    # re-querying the same deterministic engine gives KL 0 → every change "fails" (run #3b FP8: KL 0.027 vs 0)
    f7 = steps.build_configs({"variant": "fi-chunk"}, PROBE, TEMPLATE)["f7"]
    assert f7["reference"]["attention-backend"] == "flashinfer"
    assert f7["noise"]["attention-backend"] == "triton" and "kv-cache-dtype" not in f7["noise"]
    _, noise, _, env = steps.f7_placement(f7, "0,1", side="noise")
    assert noise["attention-backend"] == "triton" and env["CUDA_VISIBLE_DEVICES"] == "1"
    old = {k: v for k, v in f7.items() if k != "noise"}  # f7.json written before this change
    assert steps.f7_placement(old, "", side="noise")[1] == f7["reference"]


LABELS = {
    "bf16": {},
    "fp8": {"_model": "qwen3-4b-fp8", "kv-cache-dtype": "fp8_e4m3"},
    "int4": {"_model": "qwen3-4b-w4a16"},
    "int4-kvfp8": {"_model": "qwen3-4b-w4a16", "kv-cache-dtype": "fp8_e4m3"},
    "bf16-noise": {"attention-backend": "triton"},
}
INT4 = {"_model": "qwen3-4b-w4a16"}
KV = {"kv-cache-dtype": "fp8_e4m3"}
QC_PROBE = {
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
    v = QC_PROBE["variants"]
    assert steps.label_for(v["bf16"], LABELS, noise="bf16-noise") == "bf16"  # never the noise label
    assert steps.label_for(v["fp8-chunk256"], LABELS) == "fp8"  # chunking does not change the numbers
    assert steps.label_for(v["int4"], LABELS) == "int4"
    assert steps.label_for(v["int4-kvfp8-fcfs"], LABELS) == "int4-kvfp8"
    assert steps.label_for(v["bf16-kvfp8"], LABELS) is None


def test_only_variants_whose_label_passed_may_win_and_check_variants_never():
    gate = {"fp8": {"pass": True}, "int4": {"pass": False}, "int4-kvfp8": {"pass": True}}
    ok = steps.allowed_variants(QC_PROBE["variants"], LABELS, "bf16", "bf16-noise", gate)
    assert ok == ["bf16", "fp8-chunk256", "int4-kvfp8-fcfs"]
    # no gate (quality step failed): only the reference weights
    assert steps.allowed_variants(QC_PROBE["variants"], LABELS, "bf16", "bf16-noise", None) == ["bf16"]


def test_int4_variants_and_labels_are_dropped_when_the_int4_engine_failed_the_preflight():
    engines = {"int4": INT4, "hicache": {"enable-hierarchical-cache": True}}
    bad = steps.failed_keys({"int4_ok": False, "hicache_ok": True}, engines)
    assert bad == {("qwen3-4b-w4a16", None)}
    kept, dropped = steps.drop_failed(QC_PROBE["variants"], bad)
    assert dropped == ["int4", "int4-kvfp8-fcfs"] and "fp8-chunk256" in kept
    assert steps.failed_keys({"int4_ok": True}, engines) == set()


def test_best_config_takes_base_flags_winner_flags_weights_and_env():
    template = {
        "name": "g4-capacity-best",
        "model": "qwen3-4b",
        "engine_args": {},
        "sampling": {"temperature": 0},
    }
    exp, env = steps.best_config("int4-kvfp8-fcfs", QC_PROBE, template)
    assert exp["model"] == "qwen3-4b-w4a16" and exp["sampling"] == {"temperature": 0}
    assert exp["engine_args"] == {
        "attention-backend": "flashinfer",
        "enable-mixed-chunk": True,
        "kv-cache-dtype": "fp8_e4m3",
        "schedule-policy": "fcfs",
    }
    assert env == {"X": "1"}
    with pytest.raises(KeyError):
        steps.best_config("nope", QC_PROBE, template)


def test_cache_configs_are_three_fixed_steady_state_levels_at_the_same_u():
    best = {"name": "b", "model": "qwen3-4b-fp8", "engine": "sglang-default", "sampling": {"temperature": 0},
            "engine_args": {"kv-cache-dtype": "fp8_e4m3"}}  # fmt: skip
    on = {"name": "on", "model": "qwen3-4b", "engine_args": {"enable-cache-report": True},
          "search": {"warmup_s": 300, "measure_s": 600}}  # fmt: skip
    off = {**on, "engine_args": {"enable-cache-report": True, "disable-radix-cache": True}}
    cfgs = steps.cache_configs(best, {"on": on, "off": off}, users=180, hicache_ok=True)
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
    assert list(steps.cache_configs(best, {"on": on, "off": off}, 180, hicache_ok=False)) == [
        "cache-on",
        "cache-off",
    ]


def test_standard_users_from_capacity_json():
    cap = {"tiers": [{"tier": "strict", "c_max": 0, "users_mean_z": 0}, {"tier": "standard", "c_max": 5,
           "users_mean_z": 301.6}]}  # fmt: skip
    assert steps.standard_users(cap) == 302
    assert steps.standard_users(None) is None
    cap["tiers"][1]["c_max"] = 0
    assert steps.standard_users(cap) is None  # nothing passed: the step falls back to session 3's U


def test_missing_flags_and_deadline():
    assert steps.missing_flags(
        "--kv-cache-dtype X --hicache-size N", ["kv-cache-dtype", "enable-hierarchical-cache"]
    ) == ["enable-hierarchical-cache"]
    assert steps.deadline_for(None, 30) is None and steps.deadline_for(10_000.0, 30) == 8200.0


def test_a_failed_kv_dtype_drops_only_entries_with_those_weights_and_that_kv_dtype():
    fp8 = {"_model": "qwen3-4b-fp8"}
    hicache = {"enable-hierarchical-cache": True}
    engines = {"fp8-kvfp4": {**fp8, "kv-cache-dtype": "nvfp4"}, "hicache": hicache}
    pre = {"engines": {"fp8-kvfp4": {"ok": False}, "hicache": {"ok": False}}}
    bad = steps.failed_keys(pre, engines)
    assert bad == {("qwen3-4b-fp8", "nvfp4")}
    variants = {
        "fp8": {**fp8, "kv-cache-dtype": "fp8_e4m3"},
        "fp8-kvfp4": {**fp8, "kv-cache-dtype": "nvfp4"},
        "fp8-kvfp4-chunk256": {**fp8, "kv-cache-dtype": "nvfp4", "chunked-prefill-size": 256},
        "bf16": {},
    }
    kept, dropped = steps.drop_failed(variants, bad)
    assert dropped == ["fp8-kvfp4", "fp8-kvfp4-chunk256"] and list(kept) == ["fp8", "bf16"]


# ---- REUSE_FROM -------------------------------------------------------------------------------------------
QCFG = {"n": 50, "seed": 0, "labels": {"fp8": {"_model": "qwen3-4b-fp8", "kv-cache-dtype": "fp8_e4m3"}}}
BASE = {"attention-backend": "flashinfer"}
META = {"n": 50, "seed": 0}
ROWS = [{"id": str(i)} for i in range(100)]


def test_a_complete_raw_file_with_the_same_n_seed_and_flags_is_reused():
    old = {"engine_args": BASE, "quality": QCFG}
    assert steps.quality_reusable("fp8", QCFG, BASE, META, ROWS, old)[0]
    assert steps.quality_reusable("fp8", QCFG, BASE, META, ROWS, None) == (
        True,
        "same label, n, seed; earlier config not saved (flags unverified)",
    )


def test_a_broken_or_different_raw_file_is_measured_again():
    oom = ROWS[:90] + [{"id": "x", "error": "OOM"}] * 10  # 10 % failed (session #4's bf16: 88 %)
    assert steps.quality_reusable("fp8", QCFG, BASE, META, oom, None) == (False, "10% failed tasks")
    assert not steps.quality_reusable("fp8", QCFG, BASE, {"n": 20, "seed": 0}, ROWS, None)[0]
    other_kv = {"engine_args": BASE, "quality": {**QCFG, "labels": {"fp8": {"_model": "qwen3-4b-fp8"}}}}
    assert steps.quality_reusable("fp8", QCFG, BASE, META, ROWS, other_kv) == (
        False,
        "other engine flags / weights",
    )
    other_base = {"engine_args": {"attention-backend": "triton"}, "quality": QCFG}
    assert not steps.quality_reusable("fp8", QCFG, BASE, META, ROWS, other_base)[0]
    assert not steps.quality_reusable("fp8", QCFG, BASE, META, [], None)[0]


PEXP = {
    "model": "qwen3-4b",
    "engine": "sglang-default",
    "engine_args": BASE,
    "workload": "w.yaml",
    "prompts": "corpus",
    "sampling": {"temperature": 0},
    "probe": {"concurrency": [4, 8], "measure_s": 60},
    "seed": 0,
    "variants": {"fp8": {"_model": "qwen3-4b-fp8"}, "int4": {"_model": "qwen3-4b-w4a16"}},
}


def test_a_probe_variant_is_reused_only_inside_the_same_experiment():
    assert steps.probe_reusable(PEXP, PEXP, "fp8")
    assert not steps.probe_reusable(PEXP, {**PEXP, "variants": {"fp8": {}}}, "fp8")  # other weights
    assert not steps.probe_reusable(PEXP, {**PEXP, "sampling": {"temperature": 0.7}}, "fp8")
    assert not steps.probe_reusable(PEXP, {**PEXP, "probe": {"concurrency": [4, 8], "measure_s": 30}}, "fp8")
    assert not steps.probe_reusable(PEXP, {**PEXP, "variants": {"int4": {}}}, "fp8")  # not measured there


def test_reuse_copies_raw_files_and_probe_rows_and_records_where_from(tmp_path):
    import json

    import polars as pl
    import yaml

    old = tmp_path / "old_session4"
    (old / "quality" / "raw").mkdir(parents=True)
    (old / "quality" / "raw" / "fp8.jsonl").write_text(
        "\n".join(json.dumps(x) for x in [{"meta": META}, *ROWS]) + "\n"
    )
    (old / "probe").mkdir()
    (old / "probe" / "config.resolved.yaml").write_text(yaml.safe_dump(PEXP))
    pl.DataFrame(
        {"variant": ["fp8", "fp8", "int4"], "concurrency": [4, 8, 4], "status": ["ok", "failed", "ok"]}
    ).write_parquet(old / "probe" / "probe.parquet")
    new = tmp_path / "new"
    q = steps.reuse_quality({"engine_args": BASE, "quality": QCFG}, [old], new / "quality")
    assert q["fp8"]["from"] == str(old) and (new / "quality" / "raw" / "fp8.jsonl").exists()
    exp = {**PEXP, "variants": {"fp8": PEXP["variants"]["fp8"], "int4-kvfp8": {"_model": "qwen3-4b-w4a16"}}}
    p = steps.reuse_probe(exp, [old], new / "probe")
    assert p == {"fp8": {"from": str(old), "levels": [4]}}  # the failed C = 8 is measured again
    assert pl.read_parquet(new / "probe" / "probe.parquet")["variant"].to_list() == ["fp8"]
    steps._record_reuse(new, "quality", q)
    steps._record_reuse(new, "probe", p)
    assert set(json.loads((new / "reuse.json").read_text())) == {"quality", "probe"}


def test_validation_can_change_engine_flags_of_the_reused_config():
    """#4e: the #4 winner + chunked-prefill-size 256, validated at the same levels."""
    cap = {"tiers": [{"tier": "standard", "users_mean_z": 498.0}]}
    exp = {"name": "b", "engine_args": {"attention-backend": "flashinfer", "kv-cache-dtype": "fp8_e4m3"}}
    out, _ = steps.build_validation(exp, cap, users=[300], engine_args={"chunked-prefill-size": 256})
    assert out["engine_args"] == {
        "attention-backend": "flashinfer",
        "kv-cache-dtype": "fp8_e4m3",
        "chunked-prefill-size": 256,
    }
    assert exp["engine_args"] == {
        "attention-backend": "flashinfer",
        "kv-cache-dtype": "fp8_e4m3",
    }  # untouched


# ---- multi-LoRA (plans lora-*) --------------------------------------------------------------------------
FP8_EXP = {
    "name": "b",
    "model": "qwen3-4b-fp8",
    "engine_args": {"attention-backend": "flashinfer", "kv-cache-dtype": "fp8_e4m3"},
}
CAP450 = {"tiers": [{"tier": "standard", "users_mean_z": 498.0}]}


def test_lora_settings_name_one_adapter_path_each_and_default_slots():
    exp_key, flags = steps.lora_settings({"rank": 16, "n": 3, "dist": "zipf"}, "/r")
    assert exp_key == {"n": 3, "dist": "zipf", "s": 1.0}
    assert flags == {
        "enable-lora": True,
        "lora-paths": ["a0=/r/r16/a0", "a1=/r/r16/a1", "a2=/r/r16/a2"],
        "max-lora-rank": 16,
        "max-loras-per-batch": 4,  # n + 1: the base (canary requests) takes a slot too
    }
    assert steps.lora_settings({"rank": 64, "n": 64}, "/r")[1]["max-loras-per-batch"] == 8  # SGLang default
    assert (
        steps.lora_settings({"rank": 16, "n": 64, "max_per_batch": 16}, "/r")[1]["max-loras-per-batch"] == 16
    )
    assert steps.lora_settings({"rank": 16, "n": 1}, "~/loras")[1]["lora-paths"][0].startswith("a0=/")


def test_lora_validation_adds_the_users_pick_and_the_lora_flags_after_the_chunk():
    lora = {"rank": 16, "n": 16, "dist": "uniform", "s": 1.0}
    out, levels = steps.build_validation(
        FP8_EXP, CAP450, users=[450], engine_args={"chunked-prefill-size": 256}, lora=lora, lora_root="/l"
    )
    assert levels == [450] and out["model"] == "qwen3-4b-fp8"
    assert out["lora"] == {"n": 16, "dist": "uniform", "s": 1.0}
    args = out["engine_args"]
    assert args["chunked-prefill-size"] == 256 and args["kv-cache-dtype"] == "fp8_e4m3"
    assert len(args["lora-paths"]) == 16 and args["max-lora-rank"] == 16 and args["max-loras-per-batch"] == 8
    assert "lora" not in steps.build_validation(FP8_EXP, CAP450, users=[450])[0]  # no LoRA → base model


VLLM_R16_N16 = {
    "enable-lora": True,
    "lora-modules": [f"a{i}=/l/r16/a{i}" for i in range(16)],
    "max-lora-rank": 16,
    "max-loras": 8,  # = SGLang's 8 slots at n = 16 (the base takes none in vLLM)
    "max-cpu-loras": 16,  # all adapters stay in CPU memory (default = max-loras: LRU reloads from disk)
}


def test_vllm_lora_settings_flags_for_rank16_and_rank64_with_16_adapters():
    exp_key, flags = steps.lora_settings({"rank": 16, "n": 16, "dist": "zipf"}, "/l", "vllm")
    assert exp_key == {"n": 16, "dist": "zipf", "s": 1.0, "style": "model"}
    assert flags == VLLM_R16_N16
    _, flags64 = steps.lora_settings({"rank": 64, "n": 16}, "/l", "vllm")
    assert flags64 == {
        **VLLM_R16_N16,
        "lora-modules": [f"a{i}=/l/r64/a{i}" for i in range(16)],
        "max-lora-rank": 64,
    }
    # SGLang's call is unchanged (the default kind)
    assert steps.lora_settings({"rank": 16, "n": 16}, "/l") == steps.lora_settings(
        {"rank": 16, "n": 16}, "/l", "sglang"
    )


def test_vllm_lora_slots_cpu_cache_and_rank_rules():
    assert steps.lora_settings({"rank": 16, "n": 4}, "/l", "vllm")[1]["max-loras"] == 4  # min(8, n)
    _, f = steps.lora_settings({"rank": 16, "n": 64, "max_per_batch": 16}, "/l", "vllm")
    assert f["max-loras"] == 16 and f["max-cpu-loras"] == 64  # cpu cache >= n and >= max-loras
    _, f = steps.lora_settings({"rank": 16, "n": 2, "max_per_batch": 8}, "/l", "vllm")
    assert f["max-cpu-loras"] == 8  # vLLM refuses max-cpu-loras < max-loras
    with pytest.raises(ValueError, match="max-lora-rank"):
        steps.lora_settings({"rank": 12, "n": 4}, "/l", "vllm")  # not in vLLM's fixed set
    assert 16 in steps.VLLM_LORA_RANKS and 64 in steps.VLLM_LORA_RANKS


def test_lora_check_body_selects_the_adapter_the_engines_way():
    assert steps.lora_check_body("a3") == {"lora_path": "a3"}
    assert steps.lora_check_body("a3", "vllm") == {"model": "a3"}


def test_vllm_lora_preflight_asks_by_model_name_and_flags_a_look_alike_adapter(tmp_path, monkeypatch):
    started, asked = [], []

    class Eng(_Engine):
        def __init__(self, exp):
            super().__init__(exp.get("model"))
            started.append((exp.get("model"), exp["engine_args"]))

    monkeypatch.setattr(steps, "_engine_pack", lambda exp, entry, log: Eng(exp))
    monkeypatch.setattr(steps, "check_chat", lambda url, extra=None: asked.append(extra) or "hi there")
    exp = {**FP8_EXP, "engine": "vllm-default", "engine_args": {"max-num-batched-tokens": 256}}
    v = steps.run_lora_preflight(exp, {"fp8": {}}, {"rank": 16, "n": 6}, "/l", tmp_path, kind="vllm")
    assert asked == [None] + [{"model": f"a{i}"} for i in range(4)]
    assert started[0][1]["max-loras"] == 6 and started[0][1]["lora-modules"][0] == "a0=/l/r16/a0"
    assert v["base"] == "fp8" and not v["fallback"]
    assert v["tried"]["fp8"]["adapter_differs"] is False  # every answer equal to the base's
    monkeypatch.setattr(
        steps, "check_chat", lambda url, extra=None: "base" if extra is None else f"lora {extra['model']}"
    )
    v = steps.run_lora_preflight(exp, {"fp8": {}}, {"rank": 16, "n": 4}, "/l", tmp_path, kind="vllm")
    assert v["tried"]["fp8"]["adapter_differs"] is True
    sg = steps.run_lora_preflight(FP8_EXP, {"fp8": {}}, {"rank": 16, "n": 4}, "/l", tmp_path)
    assert "adapter_differs" not in sg["tried"]["fp8"]  # SGLang's verdict has no new keys


def test_a_fallback_base_swaps_the_weights_and_null_drops_a_flag():
    base = {"_model": "qwen3-4b", "kv-cache-dtype": None}
    out, _ = steps.build_validation(
        FP8_EXP, CAP450, users=[450], engine_args={"chunked-prefill-size": 256}, base=base
    )
    assert out["model"] == "qwen3-4b"
    assert out["engine_args"] == {"attention-backend": "flashinfer", "chunked-prefill-size": 256}
    assert FP8_EXP["engine_args"]["kv-cache-dtype"] == "fp8_e4m3"  # untouched
    dry = steps.apply_base({**FP8_EXP, "model_path": "-"}, {"_model": "qwen3-4b"})
    assert dry["model"] == "qwen3-4b-fp8"  # a literal model_path (dry run) keeps its weights
    assert steps.apply_base(FP8_EXP, None) is FP8_EXP


BASES = {
    "fp8": {},
    "bf16": {"_model": "qwen3-4b"},
    "bf16-kvbf16": {"_model": "qwen3-4b", "kv-cache-dtype": None},
}


def test_lora_verdict_is_the_first_base_that_answered_and_says_fallback():
    v = steps.lora_verdict({"fp8": {"ok": True}}, BASES)
    assert v["base"] == "fp8" and v["fallback"] is False and v["overrides"] == {}
    v = steps.lora_verdict({"fp8": {"ok": False, "error": "x"}, "bf16": {"ok": True}}, BASES)
    assert v["base"] == "bf16" and v["fallback"] is True and v["overrides"] == {"_model": "qwen3-4b"}
    none = steps.lora_verdict({n: {"ok": False} for n in BASES}, BASES)
    assert none["base"] is None and none["fallback"] is False and none["overrides"] is None
    assert steps.lora_base_shell(v) == "LORA_BASE=bf16\nLORA_FALLBACK=1"
    assert steps.lora_base_shell(none) == "LORA_BASE=none\nLORA_FALLBACK=0"


def test_a_fallback_base_can_lower_the_users_and_it_is_not_an_engine_flag():
    v = {"base": "bf16", "fallback": True, "overrides": {"_model": "qwen3-4b", "_users": 200}}
    assert steps.lora_base_shell(v) == "LORA_BASE=bf16\nLORA_FALLBACK=1\nLORA_USERS=200"
    out = steps.apply_base(FP8_EXP, v["overrides"])
    assert "_users" not in out["engine_args"] and out["model"] == "qwen3-4b"


def test_lora_preflight_tries_bases_in_order_stops_at_the_first_that_answers(tmp_path, monkeypatch):
    started, asked = [], []

    class Eng(_Engine):
        def __init__(self, exp):
            super().__init__(exp.get("model"), fail_ready=exp.get("model") == "qwen3-4b-fp8")
            started.append((exp.get("model"), exp["engine_args"]))

    monkeypatch.setattr(steps, "_engine_pack", lambda exp, entry, log: Eng(exp))
    monkeypatch.setattr(steps, "check_chat", lambda url, extra=None: asked.append(extra) or "hi there")
    v = steps.run_lora_preflight(FP8_EXP, BASES, {"rank": 16, "n": 6}, "/l", tmp_path)
    assert [m for m, _ in started] == ["qwen3-4b-fp8", "qwen3-4b"]  # FP8 failed → bf16 + FP8 KV answered
    assert started[1][1]["kv-cache-dtype"] == "fp8_e4m3" and started[1][1]["enable-lora"] is True
    assert asked == [None] + [{"lora_path": f"a{i}"} for i in range(4)]  # base + 4 adapters (of 6 loaded)
    assert v["base"] == "bf16" and v["fallback"] and "out of memory" in v["tried"]["fp8"]["error"]
    saved = __import__("json").loads((tmp_path / "lora-base.json").read_text())
    assert saved["base"] == "bf16" and saved["lora"] == {"rank": 16, "n": 6}


LORA_PLANS = [
    "lora-r16-n1-zipf",
    "lora-r16-n16-zipf",
    "lora-r16-n64-zipf",
    "lora-r64-n16-zipf",
    "lora-r16-n64-uniform",
]


def test_lora_plans_read_the_preflight_verdict_and_serve_their_adapters():
    import json

    pre = steps.load_plan("lora-preflight")["params"]
    assert list(json.loads(pre["LORA_BASES"]))[0] == "fp8" and pre["VALIDATE_IF_FALLBACK"] == "1"
    assert steps.load_plan("lora-preflight")["steps"][:2] == ["loras", "lora-preflight"]
    seen = set()
    for name in LORA_PLANS:
        plan = steps.load_plan(name)
        p = plan["params"]
        assert plan["steps"][0] == "loras" and p["LORA_BASE_FROM"] == "lora-preflight"
        assert p["VALIDATE_USERS"] == "450" and json.loads(p["VALIDATE_ENGINE_ARGS"]) == {
            "chunked-prefill-size": 256
        }
        spec = json.loads(p["VALIDATE_LORA"])
        seen.add((spec["rank"], spec["n"], spec["dist"]))
        assert name == f"lora-r{spec['rank']}-n{spec['n']}-{spec['dist']}"
    assert len(seen) == 5


def test_lora_capacity_plans_run_fixed_levels_on_fp8_without_the_preflight():
    """Session 13: LoRA at the knee (U 150-300), not at overload. FP8 + LoRA is known OK, so no LORA_BASE_FROM
    (validate.sh keeps the config's own FP8 base), no preflight step; slots are the tune plan's only knob."""
    import json

    want = {  # plan: (levels, rank, n, dist, slots)
        "lora-cap-a": ("150,225,300", 16, 16, "zipf", None),
        "lora-cap-b": ("150,225", 64, 16, "zipf", None),
        "lora-cap-c": ("150,225", 16, 64, "uniform", None),
        "lora-tune-slots": ("225", 16, 64, "uniform", 16),
    }
    for name, (levels, rank, n, dist, slots) in want.items():
        plan = steps.load_plan(name)
        p = plan["params"]
        assert plan["steps"] == ["loras", "validate", "report", "push"] and "LORA_BASE_FROM" not in p
        assert p["VALIDATE_USERS"] == levels
        assert json.loads(p["VALIDATE_ENGINE_ARGS"]) == {"chunked-prefill-size": 256}
        spec = json.loads(p["VALIDATE_LORA"])
        assert (spec["rank"], spec["n"], spec["dist"], spec.get("max_per_batch")) == (rank, n, dist, slots)
        flags = steps.lora_settings(spec, "/l")[1]
        assert flags["max-loras-per-batch"] == (slots or min(8, n + 1))
        assert "enable-lora-overlap-loading" not in flags


def test_vllm_lora_plans_share_the_engine_and_the_verdict_and_cover_the_four_levels():
    import json

    pre, cap = (steps.load_plan(n) for n in ("lora-vllm-preflight", "lora-cap-vllm"))
    assert (pre["session_no"], cap["session_no"]) == ("14a", "14b")
    assert pre["steps"][:2] == ["loras", "lora-preflight"] and cap["steps"][0] == "loras"
    p, c = pre["params"], cap["params"]
    for q in (p, c):  # the validate-u-vllm engine: FP8 + FP8 KV (preset), Triton FP8 GEMM, budget 256
        assert q["VALIDATE_ENGINE"] == "vllm-default"
        assert json.loads(q["VALIDATE_ENGINE_ARGS"]) == {
            "max-num-batched-tokens": 256,
            "linear-backend": "triton",
        }
        assert q["LORA_BASE_FROM"] == "lora-vllm-preflight"
    assert c["VALIDATE_USERS"] == "225,300,375,450" and c["VALIDATION_MEASURE_S"] == 600
    assert json.loads(c["VALIDATE_LORA"]) == {"rank": 16, "n": 16, "dist": "zipf", "s": 1.0}
    assert json.loads(p["LORA_PREFLIGHT"]) == {"rank": 16, "n": 16} and p["VALIDATE_IF_FALLBACK"] == "1"
    bases = json.loads(p["LORA_BASES"])
    assert list(bases) == ["fp8", "bf16", "bf16-kvbf16"] and bases["fp8"] == {}
    assert all(b["_users"] == 200 and b["_model"] == "qwen3-4b" for n, b in bases.items() if n != "fp8")
    assert (
        bases["bf16-kvbf16"]["kv-cache-dtype"] == "auto"
    )  # vLLM's kv dtype is a preset arg: null would not drop it
    assert cap["deadline_guard"] and cap["time_cap_h"] >= 1.2 and pre["time_cap_h"] >= 0.75


# ---- another engine on the reused config (plan validate-vllm, GPU session #7a) ---------------------------
def test_validate_engine_replaces_engine_and_flags_not_merges_them():
    """The reused winner's flags are SGLang's (attention-backend, enable-mixed-chunk, fp8_e4m3 …): vLLM would
    refuse them, so VALIDATE_ENGINE + VALIDATE_ENGINE_ARGS give the new engine's flags alone."""
    exp = {
        **FP8_EXP,
        "engine": "sglang-default",
        "engine_args": {**FP8_EXP["engine_args"], "enable-mixed-chunk": True},
    }
    out, levels = steps.build_validation(
        exp, CAP450, users=[450], engine_args={"max-num-batched-tokens": 256}, engine="vllm-default"
    )
    assert out["engine"] == "vllm-default" and levels == [450]
    assert out["engine_args"] == {"max-num-batched-tokens": 256}
    assert out["model"] == "qwen3-4b-fp8" and out["search"]["levels"] == [450]  # model, load, levels kept
    assert exp["engine"] == "sglang-default" and "attention-backend" in exp["engine_args"]  # input untouched
    bare, _ = steps.build_validation(exp, CAP450, users=[450], engine="vllm-default")
    assert bare["engine_args"] == {}  # the preset's own flags only


def test_validate_without_engine_keeps_the_experiments_engine():
    exp = {**FP8_EXP, "engine": "sglang-default"}
    out, _ = steps.build_validation(exp, CAP450, users=[450], engine_args={"chunked-prefill-size": 256})
    assert out["engine"] == "sglang-default" and out["engine_args"]["attention-backend"] == "flashinfer"


def test_validate_engine_vllm_and_lora_give_vllms_flags_and_the_model_style():
    """LoRA on another engine: the flags follow the effective engine (VALIDATE_ENGINE), not the old one."""
    exp = {**FP8_EXP, "engine": "sglang-default"}
    out, _ = steps.build_validation(
        exp,
        CAP450,
        users=[225],
        engine_args={"max-num-batched-tokens": 256, "linear-backend": "triton"},
        engine="vllm-default",
        lora={"rank": 16, "n": 16, "dist": "zipf", "s": 1.0},
        lora_root="/l",
    )
    assert out["engine"] == "vllm-default" and out["lora"] == {
        "n": 16,
        "dist": "zipf",
        "s": 1.0,
        "style": "model",
    }
    assert out["engine_args"] == {
        "max-num-batched-tokens": 256,
        "linear-backend": "triton",
        **VLLM_R16_N16,
    }
    assert "attention-backend" not in out["engine_args"] and "lora-paths" not in out["engine_args"]
    # the same experiment on SGLang is unchanged: no style key, lora-paths, max-loras-per-batch
    sg, _ = steps.build_validation(exp, CAP450, users=[225], lora={"rank": 16, "n": 16}, lora_root="/l")
    assert (
        "style" not in sg["lora"]
        and "lora-paths" in sg["engine_args"]
        and "lora-modules" not in sg["engine_args"]
    )
    # the dry run: a fake (inline) engine, the kind comes from the plan
    dry = {**FP8_EXP, "engine": {"kind": "custom"}}
    d, _ = steps.build_validation(
        dry, CAP450, users=[4], lora={"rank": 16, "n": 4}, lora_root="/l", lora_kind="vllm"
    )
    assert d["lora"]["style"] == "model" and d["engine_args"]["max-loras"] == 4
    assert "style" not in steps.build_validation(dry, CAP450, users=[4], lora={"rank": 16, "n": 4})[0]["lora"]


def test_engine_kind_reads_the_preset_and_rejects_unknown_ones():
    assert steps.engine_kind("sglang-default") == "sglang" and steps.engine_kind("vllm-default") == "vllm"
    with pytest.raises(SystemExit):
        steps.engine_kind("nope")


def test_validate_vllm_plan_runs_vllm_at_u450_like_validate_lpm():
    import json

    p = steps.load_plan("validate-vllm")["params"]
    lpm = steps.load_plan("validate-lpm")["params"]
    assert p["VALIDATE_ENGINE"] == "vllm-default" and "VALIDATE_ENGINE" not in lpm
    for key in ("VALIDATE_FROM", "VALIDATE_USERS", "VALIDATION_MEASURE_S"):
        assert p[key] == lpm[key]  # same reused config, load and window as #4e / #4i
    assert json.loads(p["VALIDATE_ENGINE_ARGS"]) == {"max-num-batched-tokens": 256}
    assert (
        steps.load_plan("validate-vllm")["session_no"] == "7a"
        and steps.load_plan("validate-vllm")["steps"][0] == "validate"
    )


# ---- VALIDATE_SEARCH: find the largest U instead of fixed levels ------------------------------------------

SEARCH = {
    "start": 1350,
    "max_users": 4096,
    "rel_tol": 0.05,
    "tiers": ["standard", "relaxed"],
    "confirm": True,
    "known": {"450": {"standard": 1.0, "relaxed": 1.0}, "1350": {"standard": 0.98, "relaxed": 1.0}},
}


def test_validate_search_sets_the_search_and_leaves_fixed_unset():
    exp, levels = steps.build_validation({"name": "b"}, CAP450, measure_s=600, search=SEARCH)
    s = exp["search"]
    assert levels == [1350] and "fixed" not in s and "levels" not in s
    assert (s["start"], s["max_users"], s["rel_tol"]) == (1350, 4096, 0.05)
    assert s["tiers"] == ["standard", "relaxed"] and s["confirm"] and s["deadline_stop"]
    assert s["known"] == {
        "450": {"standard": 1.0, "relaxed": 1.0},
        "1350": {"standard": 0.98, "relaxed": 1.0},
    }
    assert s["stationary_start"] and s["measure_s"] == 600 and s["max_measure_s"] == 900


def test_validate_search_drops_a_fixed_search_of_the_reused_config():
    reused = {"name": "b", "search": {"fixed": True, "levels": [450], "min_requests": 5, "warmup_s": 20}}
    s = steps.build_validation(reused, CAP450, search={"start": 100})[0]["search"]
    assert "fixed" not in s and "levels" not in s and "min_requests" not in s and s["warmup_s"] == 20
    assert "tiers" not in s and "known" not in s and "confirm" not in s  # unset = the search defaults
    assert s["rel_tol"] == 0.05 and s["max_users"] == 100


def test_validate_without_search_is_unchanged():
    """Defaults stay byte-identical: no search key leaks into a fixed validation."""
    exp, levels = steps.build_validation({"name": "b"}, CAP450, users=[300, 450])
    assert exp["search"] == {
        "start": 300,
        "max_users": 450,
        "rel_tol": 0,
        "fixed": True,
        "levels": [300, 450],
        "stationary_start": True,
        "measure_s": steps.VALIDATION_MEASURE_S,
        "max_measure_s": steps.VALIDATION_MEASURE_S + 300,
    }


def test_validate_search_is_clamped_in_the_dry_run_and_checked():
    s = steps.build_validation({"name": "b"}, CAP450, max_users=8, search=SEARCH)[0]["search"]
    assert (s["start"], s["max_users"]) == (2, 8) and "known" not in s  # known levels above the clamp dropped
    with pytest.raises(ValueError, match="cannot be combined"):
        steps.build_validation({"name": "b"}, CAP450, users=[450], search=SEARCH)
    with pytest.raises(ValueError, match="unknown keys"):
        steps.search_settings({"start": 10, "tires": ["standard"]})
    with pytest.raises(ValueError, match="start"):
        steps.search_settings({"start": 5000, "max_users": 4096})


def test_capacity_l40s_plans_search_from_1350_with_the_l40s_levels_reused():
    import json

    for name, session, engine, args in (
        ("capacity-l40s-sglang", "10a", None, {"chunked-prefill-size": 256}),
        (
            "capacity-l40s-vllm",
            "10b",
            "vllm-default",
            {"max-num-batched-tokens": 256, "linear-backend": "triton"},
        ),
    ):
        plan = steps.load_plan(name)
        p = plan["params"]
        assert plan["session_no"] == session and plan["deadline_guard"] and plan["time_cap_h"] == 3.0
        assert plan["steps"] == ["validate", "report", "push"] and "VALIDATE_USERS" not in p
        assert p.get("VALIDATE_ENGINE") == engine and json.loads(p["VALIDATE_ENGINE_ARGS"]) == args
        assert p["VALIDATION_MEASURE_S"] == 600
        spec = json.loads(p["VALIDATE_SEARCH"])
        cfg = steps.search_settings(spec)
        assert (cfg["start"], cfg["max_users"], cfg["rel_tol"]) == (1350, 4096, 0.05)
        assert cfg["tiers"] == ["standard", "relaxed"] and cfg["confirm"] is True
        assert sorted(cfg["known"], key=int) == ["450", "900", "1350"]
        assert cfg["known"]["1350"]["standard"] >= 0.9 and cfg["known"]["1350"]["relaxed"] == 1.0
    assert steps.load_plan("capacity-l40s-vllm")["params"]["ANSWERS_REFERENCE"] == ""


# ---- quality of another engine (plan quality-vllm, GPU session #11a) --------------------------------------
def quality_vllm_exp() -> dict:
    from shared.config import CONFIG_DIR, read_yaml

    return read_yaml(CONFIG_DIR / "experiments" / "quality-vllm.yaml")


def test_an_entry_with_its_own_engine_takes_no_session_flags():
    base = {"attention-backend": "flashinfer", "enable-mixed-chunk": True}
    own = {"_engine": "vllm-default", "_model": "qwen3-4b-fp8", "linear-backend": "triton"}
    assert steps.engine_args(base, own) == ({"linear-backend": "triton"}, {}, "qwen3-4b-fp8")
    assert steps.engine_args(base, {"attention-backend": "triton"})[0] == {
        "attention-backend": "triton",
        "enable-mixed-chunk": True,
    }  # unchanged for every other entry


def test_the_quality_api_follows_the_engine_preset():
    exp = quality_vllm_exp()
    labels = exp["quality"]["labels"]
    assert steps.quality_api(steps.label_preset(exp, labels["vllm-fp8"])) == "vllm"
    assert steps.quality_api(steps.label_preset(exp, labels["fp8"])) == "sglang"
    assert steps.quality_api({"kind": "custom", "api": "vllm"}) == "vllm"  # the fake engine in the dry run


def test_vllm_fp8_label_builds_the_vllm_command_of_the_capacity_plans(tmp_path):
    exp = quality_vllm_exp()
    cmd = steps._engine_pack(exp, exp["quality"]["labels"]["vllm-fp8"], tmp_path / "x.log").command
    assert cmd[1:4] == ["-m", "vllm.entrypoints.openai.api_server", "--model"]
    assert cmd[4].endswith("qwen3-4b-instruct-2507-fp8")
    flags = " ".join(cmd[5:])
    for want in ("--linear-backend triton", "--kv-cache-dtype fp8_e4m3", "--max-num-batched-tokens 256",
                 "--served-model-name default", "--enable-prefix-caching"):  # fmt: skip
        assert want in flags, want
    assert "attention-backend" not in flags and "enable-mixed-chunk" not in flags  # SGLang's flags stay out
    sg = steps._engine_pack(exp, exp["quality"]["labels"]["fp8"], tmp_path / "y.log").command
    assert "sglang.launch_server" in " ".join(sg) and "--attention-backend flashinfer" in " ".join(
        sg
    )  # unchanged


def test_measured_kind_names_the_venv_and_rejects_mixed_or_unknown_labels():
    exp = quality_vllm_exp()
    assert steps.measured_kind(exp, ["vllm-fp8"]) == "vllm"
    assert steps.measured_kind(exp, ["bf16", "fp8"]) == "sglang"
    with pytest.raises(SystemExit):
        steps.measured_kind(exp, ["bf16", "vllm-fp8"])
    with pytest.raises(SystemExit):
        steps.measured_kind(exp, ["vllm-bf16"])


def _raw(dir_, label, n=50, seed=0, n_tasks=450, errors=0):
    import json

    rows = [{"id": str(i)} for i in range(n_tasks - errors)] + [{"id": "e", "error": "x"}] * errors
    (dir_ / f"{label}.jsonl").write_text(
        "\n".join(
            json.dumps(x)
            for x in [{"meta": {"label": label, "n": n, "seed": seed, "n_tasks": n_tasks}}, *rows]
        )
    )


def test_quality_check_passes_when_every_other_label_is_a_reused_raw_file(tmp_path):
    exp = quality_vllm_exp()
    for label in ("bf16", "fp8", "bf16-noise"):
        _raw(tmp_path, label)
    assert steps.check_quality_inputs(exp, tmp_path, ["vllm-fp8"]) == []


def test_quality_check_flags_missing_other_n_seed_task_count_and_failed_files(tmp_path):
    exp = quality_vllm_exp()
    _raw(tmp_path, "bf16", n=20)  # other n
    _raw(tmp_path, "fp8", seed=1, n_tasks=300)  # other seed + task count
    out = steps.check_quality_inputs(exp, tmp_path, ["vllm-fp8"])
    assert any(p.startswith("bf16: n / seed 20/0") for p in out)
    assert any(p.startswith("fp8: n / seed 50/1") for p in out)
    assert any("different task counts" in p for p in out)
    assert any(p.startswith("bf16-noise: no reused raw file") for p in out)
    _raw(tmp_path, "bf16", errors=353)  # session #4's bf16
    assert any(
        p.startswith("bf16: 78% failed") for p in steps.check_quality_inputs(exp, tmp_path, ["vllm-fp8"])
    )


def test_quality_check_needs_the_reference_and_noise_labels_in_the_experiment(tmp_path):
    exp = quality_vllm_exp()
    exp["quality"]["reference"] = "bf16-x"
    assert any(
        "reference label 'bf16-x'" in p
        for p in steps.check_quality_inputs(exp, tmp_path, list(exp["quality"]["labels"]))
    )


def test_reuse_skips_the_label_that_is_measured_now(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    (old / "quality" / "raw").mkdir(parents=True)
    for label in ("fp8", "vllm-fp8"):
        _raw(old / "quality" / "raw", label)
    exp = quality_vllm_exp()
    rec = steps.reuse_quality(exp, [old], new / "quality", skip=["vllm-fp8"])
    assert set(rec) == {"fp8"} and rec["fp8"]["from"] == str(old)
    assert sorted(x.name for x in (new / "quality" / "raw").glob("*")) == ["fp8.jsonl"]


def test_run_quality_pack_only_rejects_an_unknown_label(tmp_path):
    with pytest.raises(SystemExit):
        steps.run_quality_pack(quality_vllm_exp(), None, tmp_path, only=["nope"])


def test_quality_vllm_plan_measures_one_vllm_label_and_reuses_the_references_of_4c_and_4():
    plan = steps.load_plan("quality-vllm")
    p = plan["params"]
    assert plan["session_no"] == "11a" and plan["steps"] == ["quality", "report", "push"]
    assert plan["final_steps"] == ["report", "push"] and plan["deadline_guard"] and plan["time_cap_h"] <= 1.0
    assert (
        p["QUALITY_MODE"] == "engine"
        and p["QUALITY_MEASURE"] == "vllm-fp8"
        and p["QUALITY_REFERENCE"] == "bf16"
    )
    assert p["REUSE_FROM"].split(",") == [
        "results/runs/20261009-1555_session4c_int4",  # bf16 + fp8 (session #4's bf16 OOMed)
        "results/runs/20261009-1254_session4_quant-cache",  # bf16-noise
    ]
    exp = quality_vllm_exp()
    assert (exp["quality"]["n"], exp["quality"]["seed"]) == (
        50,
        0,
    )  # = the meta line of the reference raw files
    assert exp["quality"]["reference"] == p["QUALITY_REFERENCE"] and exp["quality"]["noise"] == "bf16-noise"
    assert "vllm-fp8" in exp["quality"]["labels"] and p["QUALITY_EXP"].endswith("quality-vllm.yaml")


# ---- VALIDATE_REPEATS (plans final-l4-*) ----------------------------------------------------------------


def test_repeats_make_fixed_levels_with_seeds_and_a_deadline_stop():
    cap = {"tiers": [{"tier": "standard", "users_mean_z": 498.0}]}
    spec = {"levels": [560, 260], "seeds": [1, 2, 3]}
    exp, levels = steps.build_validation({"name": "b", "search": {"min_requests": 300}}, cap, repeats=spec)
    sc = exp["search"]
    assert levels == [260, 560] and sc["levels"] == [260, 560] and sc["fixed"] and sc["deadline_stop"]
    assert sc["repeat_seeds"] == [1, 2, 3] and sc["stationary_start"] and "min_requests" not in sc
    assert sc["start"] == 260 and sc["max_users"] == 560


def test_repeats_clamp_keeps_distinct_levels_for_the_dry_run():
    cap = {"tiers": [{"tier": "standard", "users_mean_z": 498.0}]}
    spec = {"levels": [260, 560], "seeds": [1, 2]}
    assert steps.build_validation({"name": "b"}, cap, repeats=spec, max_users=4)[1] == [2, 4]
    assert steps.build_validation({"name": "b"}, cap, repeats={**spec, "levels": [500]}, max_users=4)[1] == [
        4
    ]


def test_repeats_reject_bad_specs_and_other_level_options():
    cap = {"tiers": [{"tier": "standard", "users_mean_z": 498.0}]}
    ok = {"levels": [260], "seeds": [1, 2]}
    for bad in ({"levels": [260]}, {"seeds": [1]}, {**ok, "extra": 1}, {"levels": [0], "seeds": [1]},
                {"levels": [260], "seeds": [1, 1]}):  # fmt: skip
        with pytest.raises(ValueError):
            steps.build_validation({"name": "b"}, cap, repeats=bad)
    with pytest.raises(ValueError):
        steps.build_validation({"name": "b"}, cap, repeats=ok, users=[300])
    with pytest.raises(ValueError):
        steps.build_validation({"name": "b"}, cap, repeats=ok, search={"start": 10})


def test_without_repeats_the_validation_is_unchanged():
    cap = {"tiers": [{"tier": "standard", "users_mean_z": 498.0}]}
    sc = steps.build_validation({"name": "b"}, cap, users=[300, 450])[0]["search"]
    assert "repeat_seeds" not in sc and "deadline_stop" not in sc


def test_final_plans_declare_the_engines_edges_with_three_seeds():
    import json

    sg, vl = steps.load_plan("final-l4-sglang"), steps.load_plan("final-l4-vllm")
    assert json.loads(sg["params"]["VALIDATE_REPEATS"]) == {"levels": [260, 560], "seeds": [1, 2, 3]}
    assert json.loads(vl["params"]["VALIDATE_REPEATS"]) == {"levels": [320, 615], "seeds": [1, 2, 3]}
    assert json.loads(sg["params"]["VALIDATE_ENGINE_ARGS"]) == {"chunked-prefill-size": 256}
    assert vl["params"]["VALIDATE_ENGINE"] == "vllm-default"
    assert (sg["session_no"], vl["session_no"], sg["time_cap_h"], vl["time_cap_h"]) == (
        "12a",
        "12b",
        2.0,
        2.3,
    )
    assert sg["deadline_guard"] and vl["deadline_guard"] and sg["params"]["VALIDATION_MEASURE_S"] == 600


# ---- 2xL4 layouts (plans two-l4-*, G3, note 16) -----------------------------------------------------------

TWO_L4_LEVELS = {"levels": [400, 520, 640, 800, 1100], "seeds": [1, 2, 3]}


def test_replicas_go_into_the_experiment_checked_and_filled():
    cap = {"tiers": [{"tier": "standard", "users_mean_z": 498.0}]}
    exp, levels = steps.build_validation(
        {"name": "b", "engine_args": {"kv-cache-dtype": "fp8_e4m3"}},
        cap,
        engine_args={"chunked-prefill-size": 256},
        repeats=TWO_L4_LEVELS,
        replicas={"n": 2, "policy": "length_aware"},
    )
    assert levels == [400, 520, 640, 800, 1100] and exp["search"]["repeat_seeds"] == [1, 2, 3]
    want = {"n": 2, "gpus": [0, 1], "policy": "length_aware", "long_threshold_tokens": 3000}
    assert exp["replicas"] == {**want, "long_replicas": 1, "chars_per_token": 3.8}
    assert exp["engine_args"] == {"kv-cache-dtype": "fp8_e4m3", "chunked-prefill-size": 256}
    assert "replicas" not in steps.build_validation({"name": "b"}, cap, users=[300])[0]
    with pytest.raises(ValueError, match="VALIDATE_REPLICAS"):
        steps.build_validation({"name": "b"}, cap, users=[300], replicas={"n": 2, "policy": "fastest"})


def test_two_l4_plans_compare_three_layouts_at_the_same_levels_and_engine_config():
    import json

    plans = {name: steps.load_plan(name) for name in ("two-l4-replicas", "two-l4-tp2", "two-l4-length")}
    assert [p["session_no"] for p in plans.values()] == ["15a", "15b", "15c"]
    for name, plan in plans.items():
        p = plan["params"]
        assert plan["steps"] == ["record", "validate", "report", "push"], name
        assert plan["dry_skip"] == ["record"] and plan["final_steps"] == ["report", "push"]
        assert plan["deadline_guard"] and plan["time_cap_h"] <= 3.6
        assert p["VALIDATE_FROM"] == "results/runs/20261009-1254_session4_quant-cache"  # the 1xL4 best config
        assert json.loads(p["VALIDATE_REPEATS"]) == TWO_L4_LEVELS and p["VALIDATION_MEASURE_S"] == 600
        assert json.loads(p["VALIDATE_ENGINE_ARGS"])["chunked-prefill-size"] == 256
        assert "VALIDATE_USERS" not in p and "VALIDATE_SEARCH" not in p and "VALIDATE_ENGINE" not in p
    rr, tp, la = (plans[n]["params"] for n in ("two-l4-replicas", "two-l4-tp2", "two-l4-length"))
    assert steps.replica_settings(json.loads(rr["VALIDATE_REPLICAS"]))["policy"] == "round_robin"
    assert "VALIDATE_REPLICAS" not in tp  # one engine over both GPUs
    tp_args = json.loads(tp["VALIDATE_ENGINE_ARGS"])
    assert tp_args == {"chunked-prefill-size": 256, "tp-size": 2, "enable-p2p-check": True}
    s = steps.replica_settings(json.loads(la["VALIDATE_REPLICAS"]))
    assert (s["policy"], s["long_threshold_tokens"], s["long_replicas"]) == ("length_aware", 3000, 1)


def test_two_l4_engine_flags_exist_in_the_recorded_sglang_help():
    """tp-size / enable-p2p-check are real flags of the SGLang version the runs use (session #4's --help)."""
    import json
    from pathlib import Path

    root = Path(__file__).parents[3]
    help_text = (root / "results/runs/20261009-1254_session4_quant-cache/sglang-help.txt").read_text()
    flags = json.loads(steps.load_plan("two-l4-tp2")["params"]["VALIDATE_ENGINE_ARGS"])
    assert steps.missing_flags(help_text, list(flags)) == []


# ---- 2xL4 prefill / decode disaggregation (plan two-l4-pd, note 17) --------------------------------------


def test_two_l4_pd_plan_runs_prefill_on_gpu0_decode_on_gpu1_with_the_same_engine_config():
    import json

    plan = steps.load_plan("two-l4-pd")
    p = plan["params"]
    assert plan["session_no"] == "16a" and plan["steps"] == ["record", "validate", "report", "push"]
    assert (
        plan["dry_skip"] == ["record"]
        and plan["final_steps"] == ["report", "push"]
        and plan["deadline_guard"]
    )
    assert (
        plan["time_cap_h"] >= 1.5
    )  # 4 levels took 46 min in 15c; 1.1 h left the last one to the deadline guard
    assert (
        p["VALIDATE_FROM"] == steps.load_plan("two-l4-length")["params"]["VALIDATE_FROM"]
    )  # same 1xL4 best config
    assert p["VALIDATE_ENGINE_ARGS"] == steps.load_plan("two-l4-length")["params"]["VALIDATE_ENGINE_ARGS"]
    assert json.loads(p["VALIDATE_REPEATS"]) == {
        "levels": [400, 520, 800, 1100],
        "seeds": [1],
    }  # 1-seed screen
    assert "VALIDATE_USERS" not in p and "VALIDATE_SEARCH" not in p and "VALIDATE_ENGINE" not in p
    s = steps.replica_settings(json.loads(p["VALIDATE_REPLICAS"]))
    assert (s["policy"], s["roles"], s["gpus"]) == ("pd", ["prefill", "decode"], [0, 1])
    assert s["transfer_backend"] == "mooncake_tcp" and s["ib_device"] is None  # L4 hosts: no RDMA NIC
    assert s["engine_env"] == {"MC_TCP_ENABLE_CONNECTION_POOL": "true"}


def test_two_l4_pd_engine_flags_exist_in_the_recorded_sglang_help():
    """The role flags the launcher adds are real flags (and choices) of SGLang 0.5.20 (session #4 --help)."""
    import json
    from pathlib import Path

    from gateway.domain import TRANSFER_BACKENDS, role_engine_args

    root = Path(__file__).parents[3]
    help_text = (root / "results/runs/20261009-1254_session4_quant-cache/sglang-help.txt").read_text()
    s = steps.replica_settings(json.loads(steps.load_plan("two-l4-pd")["params"]["VALIDATE_REPLICAS"]))
    flags = {k for i in range(s["n"]) for k in role_engine_args(s, i)} | {"disaggregation-ib-device"}
    assert steps.missing_flags(help_text, sorted(flags)) == []
    assert f"--disaggregation-transfer-backend {{{','.join(TRANSFER_BACKENDS)}}}" in help_text


# ---- PD debug matrix (plans pd-debug 16b / pd-debug-nixl 16c, note 18) -------------------------------------


def _pd_debug(plan: str) -> tuple[dict, list[dict], dict]:
    import json

    from measure.domain.pd_debug import probe_settings, variants

    p = steps.load_plan(plan)
    spec = json.loads(p["params"]["PD_DEBUG"])
    return p, variants(spec), probe_settings(spec)


def test_pd_debug_plan_runs_the_matrix_on_the_16a_engine_config_within_about_two_dollars():
    plan, vs, probe = _pd_debug("pd-debug")
    pd = steps.load_plan("two-l4-pd")["params"]
    assert plan["session_no"] == "16b" and plan["steps"] == ["record", "pd-debug", "push"]
    assert plan["deadline_guard"] and plan["final_steps"] == ["push"] and plan["dry_skip"] == ["record"]
    assert plan["time_cap_h"] <= 0.9  # ~$2 at ~$2.2/h for 2 x L4
    assert plan["params"]["VALIDATE_FROM"] == pd["VALIDATE_FROM"]
    assert plan["params"]["VALIDATE_ENGINE_ARGS"] == pd["VALIDATE_ENGINE_ARGS"]  # chunk 256, as 16a
    names = [v["name"] for v in vs]
    assert names[:3] == [
        "fake",
        "tcp-base",
        "tcp-fix",
    ]  # cheapest proof, the 16a baseline, the candidate fix first
    assert {
        "tcp-queue",
        "tcp-page16",
        "tcp-batch16",
        "tcp-probe",
        "tcp-loopback",
        "tcp-timeouts",
        "mooncake-auto",
    } <= set(names)
    by = {v["name"]: v for v in vs}
    # SGLang 0.5.20 refuses --disaggregation-transfer-backend fake on a prefill (16b: NO START): the fake
    # variant keeps mooncake_tcp on both engines and the router sends the fake bootstrap host instead
    assert by["fake"]["replicas"]["fake_transfer"] is True
    assert by["fake"]["replicas"]["transfer_backend"] == "mooncake_tcp"
    assert not any(v["replicas"]["fake_transfer"] for v in vs if v["name"] != "fake")
    assert by["mooncake-auto"]["replicas"]["transfer_backend"] == "mooncake"
    assert all(by[n]["replicas"]["transfer_backend"] == "mooncake_tcp" for n in names if n.startswith("tcp-"))
    assert by["tcp-base"]["replicas"]["engine_env"] == pd_env() and by["tcp-base"]["restart_decode"]
    # cheap starts (note 18); the old --disable-cuda-graph is deprecated in SGLang 0.5.20
    assert all(v["engine_args"]["disable-decode-cuda-graph"] is True for v in vs)
    assert all(v["engine_args"]["disable-prefill-cuda-graph"] is True for v in vs)
    assert not any(
        v["replicas"]["transfer_backend"] == "nixl" for v in vs
    )  # NIXL needs the image change: 16c
    assert {2, 4, 16, 64} <= set(probe["levels"]) and probe["rate_rps"] == 4 and probe["long_tokens"] >= 3000


def pd_env() -> dict:
    import json

    return json.loads(steps.load_plan("two-l4-pd")["params"]["VALIDATE_REPLICAS"])["engine_env"]


def test_pd_debug_nixl_plan_is_separate_and_every_variant_is_gated_on_the_nixl_import():
    plan, vs, _ = _pd_debug("pd-debug-nixl")
    assert plan["session_no"] == "16c" and plan["steps"] == ["record", "pd-debug", "push"]
    assert plan["time_cap_h"] <= 0.5 and plan["deadline_guard"]
    assert vs and all(
        v["replicas"]["transfer_backend"] == "nixl" and v["needs_module"] == "nixl._api" for v in vs
    )


def test_pd_debug_engine_flags_exist_in_the_recorded_sglang_help():
    from pathlib import Path

    from gateway.domain import role_engine_args

    root = Path(__file__).parents[3]
    help_text = (root / "results/runs/20261009-1254_session4_quant-cache/sglang-help.txt").read_text()
    flags: set[str] = set()
    for plan in ("pd-debug", "pd-debug-nixl"):
        _, vs, _ = _pd_debug(plan)
        for v in vs:
            flags |= set(v["engine_args"])
            flags |= {k for i in range(2) for k in role_engine_args(v["replicas"], i)}
    assert {"page-size", "disable-decode-cuda-graph", "disable-prefill-cuda-graph"} <= flags
    assert "max-running-requests" in flags
    assert steps.missing_flags(help_text, sorted(flags)) == []


def test_time_left_knows_the_pd_debug_step():
    assert "pd-debug" in steps.QUANT_STEP_MIN


def test_four_l4_pd_plan_is_a_draft_with_2p2d_sticky_prefill_and_a_valid_3p1d_variant():
    import json
    from pathlib import Path

    plan = steps.load_plan("four-l4-pd")
    p = plan["params"]
    two = steps.load_plan("two-l4-pd")["params"]
    assert (
        p["VALIDATE_ENGINE_ARGS"] == two["VALIDATE_ENGINE_ARGS"]
        and p["VALIDATE_FROM"] == two["VALIDATE_FROM"]
    )
    s = steps.replica_settings(json.loads(p["VALIDATE_REPLICAS"]))
    assert (s["policy"], s["roles"], s["gpus"]) == (
        "pd",
        ["prefill", "prefill", "decode", "decode"],
        [0, 1, 2, 3],
    )
    assert s["prefill_sticky"] is True and s["prefill_sticky_margin"] == 4
    text = (Path(__file__).parents[3] / "configs/plans/four-l4-pd.yaml").read_text()
    assert "MUST WAIT FOR THE OWNER" in text.splitlines()[0]
    variant = text.split("'{", 1)[1].split("}}'", 1)[0]  # the 3P+1D line in the header comment
    three = steps.replica_settings(json.loads("{" + variant.replace("\n#", "").replace("  ", " ") + "}}"))
    assert three["roles"] == ["prefill", "prefill", "prefill", "decode"]


# ---- 4xL4 layouts A / B / C (plans four-l4-replicas / -length / -length-sticky, note 16 §9) ----


def test_four_l4_plans_share_engine_config_and_levels_and_differ_only_in_the_router():
    import json
    from pathlib import Path

    names = ("four-l4-replicas", "four-l4-length", "four-l4-length-sticky")
    plans = {n: steps.load_plan(n) for n in names}
    two = steps.load_plan("two-l4-length")["params"]
    for n, plan in plans.items():
        p = plan["params"]
        assert plan["steps"] == ["record", "validate", "report", "push"] and plan["deadline_guard"], n
        assert (
            p["VALIDATE_FROM"] == two["VALIDATE_FROM"]
            and p["VALIDATE_ENGINE_ARGS"] == two["VALIDATE_ENGINE_ARGS"]
        )
        if n == "four-l4-replicas":
            assert json.loads(p["VALIDATE_REPEATS"]) == {"levels": [800, 1200, 1600, 2000], "seeds": [1]}
        else:  # B / C: coarse capacity search (note 16 9.1)
            assert json.loads(p["VALIDATE_SEARCH"]) == {
                "start": 800,
                "max_users": 3200,
                "rel_tol": 0.25,
                "tiers": ["standard"],
            }
        text = (Path(__file__).parents[3] / f"configs/plans/{n}.yaml").read_text()
        assert (
            "DO NOT run before the owner says so" in text.splitlines()[0]
            and "L4:4" in text
            and "UNVERIFIED" in text
        )
    a, b, c = (steps.replica_settings(json.loads(plans[n]["params"]["VALIDATE_REPLICAS"])) for n in names)
    assert (a["n"], a["policy"], a["gpus"]) == (4, "round_robin", [0, 1, 2, 3])
    assert (b["policy"], b["long_replicas"], b.get("within_group", "least_loaded")) == (
        "length_aware",
        1,
        "least_loaded",
    )
    assert (c["policy"], c["long_replicas"], c["within_group"]) == ("length_aware", 1, "prefix_hash")
    assert [p["session_no"] for p in plans.values()] == ["18a", "18b", "18c"]


# ---- 4xL4 layout B + admission control (plan four-l4-length-admit, note 16 §9.2) ----


def test_four_l4_length_admit_is_2x2_plus_admit_with_caps_from_the_passing_level():
    import json
    from pathlib import Path

    plan = steps.load_plan("four-l4-length-admit")
    p, b = plan["params"], steps.load_plan("four-l4-length-2x2-seeds")["params"]
    text = (Path(__file__).parents[3] / "configs/plans/four-l4-length-admit.yaml").read_text()
    assert "DO NOT run before the owner says so" in text.splitlines()[0]
    assert "NOT tuned on this run" in text or "Not tuned on this run" in text
    assert (p["VALIDATE_FROM"], p["VALIDATE_ENGINE_ARGS"]) == (b["VALIDATE_FROM"], b["VALIDATE_ENGINE_ARGS"])
    spec = json.loads(p["VALIDATE_REPLICAS"])
    assert {k: v for k, v in spec.items() if k != "admit"} == json.loads(b["VALIDATE_REPLICAS"])
    assert json.loads(p["VALIDATE_REPEATS"]) == {"levels": [1500], "seeds": [1]}
    assert plan["session_no"] == "18n" and plan["deadline_guard"] and plan["time_cap_h"] == 1.0
    s = steps.replica_settings(spec)
    assert s["admit"] == {"max_in_flight_long": 12, "max_in_flight_short": 16, "retry_after_s": 3}
    placeholder = spec | {"admit": spec["admit"] | {"max_in_flight_long": 0}}
    with pytest.raises(ValueError, match="VALIDATE_REPLICAS: admit: max_in_flight_long"):
        steps.replica_settings(placeholder)  # caps must be >= 1


def test_replica_settings_rejects_unknown_admit_keys():
    spec = {"n": 4, "policy": "length_aware", "admit": {"max_in_flight_long": 2, "priority": 1}}
    with pytest.raises(ValueError, match="VALIDATE_REPLICAS: admit: unknown keys"):
        steps.replica_settings(spec)


def test_validate_workers_goes_to_the_search_keys_and_one_worker_writes_nothing():
    """VALIDATE_WORKERS → search.workers (cli.run: multi-process load); unset / 1 = every earlier config."""
    search = {"start": 800, "max_users": 3200, "rel_tol": 0.25, "tiers": ["standard"]}
    out, _ = steps.build_validation(FP8_EXP, CAP450, search=search, workers=4)
    assert out["search"]["workers"] == 4
    for k in (None, 1):
        assert "workers" not in steps.build_validation(FP8_EXP, CAP450, users=[450], workers=k)[0]["search"]
    with pytest.raises(ValueError, match="VALIDATE_WORKERS"):
        steps.build_validation(FP8_EXP, CAP450, users=[450], workers=0)


def test_validate_step_passes_validate_workers():
    sh = (Path(steps.__file__).parent / "steps" / "validate.sh").read_text()
    assert '${VALIDATE_WORKERS:+--workers "$VALIDATE_WORKERS"}' in sh


def test_validate_model_swaps_the_weights_and_keeps_the_flags():
    out, _ = steps.build_validation(FP8_EXP, CAP450, users=[160], model="qwen3-30b-a3b-fp8")
    assert out["model"] == "qwen3-30b-a3b-fp8" and out["engine_args"] == FP8_EXP["engine_args"]
    assert steps.build_validation(FP8_EXP, CAP450, users=[160])[0]["model"] == FP8_EXP["model"]
    with pytest.raises(ValueError, match="VALIDATE_MODEL"):
        steps.build_validation(FP8_EXP, CAP450, users=[160], model="no-such-model")
    lit = {**FP8_EXP, "model_path": "/x"}  # a literal model_path (dry run) stays
    assert (
        "model"
        not in steps.build_validation(
            {k: v for k, v in lit.items() if k != "model"}, CAP450, users=[1], model="qwen3-30b-a3b-fp8"
        )[0]
    )


def test_moe_plans_probe_two_variants_then_search_the_30b_on_two_gpus():
    import json
    from pathlib import Path

    import yaml

    probe, cap = steps.load_plan("moe-l4-probe"), steps.load_plan("moe-l4-capacity")
    root = Path(__file__).parents[3]
    for n in ("moe-l4-probe", "moe-l4-capacity"):
        assert (
            "DO NOT run before the owner says so"
            in (root / f"configs/plans/{n}.yaml").read_text().splitlines()[0]
        )
    exp = yaml.safe_load((root / probe["params"]["PROBE_EXP"]).read_text())
    assert exp["model"] == "qwen3-30b-a3b-fp8" and set(exp["variants"]) == {"tp2", "ep2"}
    assert exp["variants"]["ep2"]["ep-size"] == 2 and exp["variants"]["tp2"]["tp-size"] == 2
    assert probe["steps"][1] == "probe" and probe["params"]["PROBE_MODE"] == "plain"
    p = cap["params"]
    assert (
        p["VALIDATE_MODEL"] == "qwen3-30b-a3b-fp8" and json.loads(p["VALIDATE_ENGINE_ARGS"])["tp-size"] == 2
    )
    cfg = steps.search_settings(json.loads(p["VALIDATE_SEARCH"]), None)
    assert (cfg["start"], cfg["max_users"], cfg["rel_tol"]) == (160, 640, 0.25)
    assert cap["deadline_guard"] and cap["time_cap_h"] == 1.5


# ---- 1xL4 standard edge below U=260 with 3 seeds (plan one-l4-edge-seeds) ----


def test_one_l4_edge_seeds_reuses_the_12a_config_at_two_levels_below_260():
    import json

    plan, ref = steps.load_plan("one-l4-edge-seeds"), steps.load_plan("final-l4-sglang")
    p, b = plan["params"], ref["params"]
    assert (p["VALIDATE_FROM"], p["VALIDATE_ENGINE_ARGS"]) == (b["VALIDATE_FROM"], b["VALIDATE_ENGINE_ARGS"])
    assert "VALIDATE_REPLICAS" not in p  # one engine on one GPU
    assert json.loads(p["VALIDATE_REPEATS"]) == {"levels": [225, 240], "seeds": [1, 2, 3]}
    assert plan["session_no"] == "24a" and plan["deadline_guard"] and plan["time_cap_h"] == 1.6


# ---- embedding sidecar on the LLM's GPU (VALIDATE_SIDECAR, plans one-l4-embed-sidecar*, note 26) ----

SIDECAR = {"model": "qwen3-embedding-0.6b", "mem_fraction": 0.12, "rate_per_s": 0.2, "input_tokens": 512}
SIDE_CAP = {"tiers": [{"tier": "standard", "users_mean_z": 225.0}]}
SIDE_EXP = {"name": "b", "engine": "sglang-default", "engine_args": {"kv-cache-dtype": "fp8_e4m3"}}
VLM = {
    "kind": "vlm",
    "model": "qwen3-vl-4b-fp8",
    "mem_fraction": 0.40,
    "rate_per_s": 0.05,
    "input_tokens": 200,
}


def test_sidecar_becomes_an_embedding_sglang_engine_with_its_own_memory_share():
    exp, _ = steps.build_validation(
        SIDE_EXP, SIDE_CAP, engine_args={"mem-fraction-static": 0.75}, sidecar=SIDECAR
    )
    (side,) = exp["sidecars"]
    assert side["kind"] == "embedding" and side["model"] == "qwen3-embedding-0.6b"
    assert side["engine"] == "sglang-default" and side["port"] == 0  # 0 = a free port
    assert side["engine_args"]["is-embedding"] and side["engine_args"]["mem-fraction-static"] == 0.12
    assert side["engine_args"]["disable-radix-cache"]  # repeated inputs are not cache hits
    assert (side["rate_per_s"], side["input_tokens"], side["limit_p95_ms"]) == (0.2, 512, 100.0)
    assert exp["engine_args"]["mem-fraction-static"] == 0.75  # the LLM's share, from VALIDATE_ENGINE_ARGS


def test_sidecar_list_form_gives_one_entry_per_model_and_checks_the_memory_sum():
    two = [SIDECAR, {**SIDECAR, "mem_fraction": 0.05, "rate_per_s": 20, "port": 30100}]
    exp, _ = steps.build_validation(SIDE_EXP, SIDE_CAP, engine_args={"mem-fraction-static": 0.7}, sidecar=two)
    assert [s["rate_per_s"] for s in exp["sidecars"]] == [0.2, 20.0] and exp["sidecars"][1]["port"] == 30100
    # SGLang 0.5.20: each process keeps (1 − fraction) of what is free at its start → Π(1 − f) left at the end
    with pytest.raises(ValueError, match="leave 0.084 of the GPU free"):
        steps.build_validation(SIDE_EXP, SIDE_CAP, engine_args={"mem-fraction-static": 0.9}, sidecar=two)


@pytest.mark.parametrize(
    "bad, why",
    [
        ({**SIDECAR, "model": "nope"}, "unknown model"),
        ({**SIDECAR, "kind": "audio"}, "not implemented"),
        ({**SIDECAR, "image_px": 1024}, "vlm keys"),
        ({**VLM, "image_px": 1000}, "multiple of 32"),
        ({**VLM, "max_tokens": 0}, "max_tokens <= 2048"),
        ({**SIDECAR, "rate": 1}, "unknown keys"),
        ({**SIDECAR, "rate_per_s": 0}, "rate_per_s > 0"),
        ({**SIDECAR, "mem_fraction": 0.6}, "mem_fraction <= 0.5"),
        ([{**SIDECAR, "port": 99}], "out of range"),
        ([], "empty list"),
    ],
)
def test_sidecar_rejects_bad_specs(bad, why):
    with pytest.raises(ValueError, match=why):
        steps.sidecar_settings(bad, SIDE_EXP, 0.75)


def test_sidecar_needs_the_llm_memory_share_and_unset_changes_nothing():
    with pytest.raises(ValueError, match="mem-fraction-static"):
        steps.build_validation(SIDE_EXP, SIDE_CAP, sidecar=SIDECAR)
    plain, _ = steps.build_validation(SIDE_EXP, SIDE_CAP, engine_args={"chunked-prefill-size": 256})
    assert "sidecars" not in plain  # VALIDATE_SIDECAR unset: the experiment of every earlier plan


def test_sidecar_on_the_dry_runs_fake_engine_reuses_it_with_its_model_path():
    fake = {"name": "b", "model_path": "-", "engine": {"kind": "custom", "command": ["x"]}}
    (side,) = steps.sidecar_settings({**SIDECAR, "port": 30100}, fake, 0.75)
    assert side["engine"] == fake["engine"] and side["engine_args"] == {}
    assert side["model_path"] == "-" and side["port"] == 0


def test_embed_sidecar_plans_are_drafts_at_u225_on_the_24a_config_with_one_engine_start_each():
    import json

    root = Path(__file__).parents[3]
    ref = steps.load_plan("one-l4-edge-seeds")
    rates = {}
    for name, session, seeds in (
        ("one-l4-embed-sidecar", "25a", [1, 2, 3]),
        ("one-l4-embed-sidecar-stress", "25b", [1]),
    ):
        plan, text = steps.load_plan(name), (root / f"configs/plans/{name}.yaml").read_text()
        assert "DRAFT, NOT RUN" in text.splitlines()[0] and "DO NOT run before the owner says so" in text
        p = plan["params"]
        assert plan["session_no"] == session and plan["deadline_guard"]
        assert plan["steps"] == ["record", "validate", "report", "push"]
        assert p["VALIDATE_FROM"] == ref["params"]["VALIDATE_FROM"]
        assert p["VALIDATION_MEASURE_S"] == ref["params"]["VALIDATION_MEASURE_S"]
        assert "VALIDATE_USERS" not in p and "VALIDATE_SEARCH" not in p
        args = json.loads(p["VALIDATE_ENGINE_ARGS"])
        assert args == {"chunked-prefill-size": 256, "mem-fraction-static": 0.75}
        assert json.loads(p["VALIDATE_REPEATS"]) == {"levels": [225], "seeds": seeds}
        exp, levels = steps.build_validation(
            SIDE_EXP,
            SIDE_CAP,
            engine_args=args,
            repeats=json.loads(p["VALIDATE_REPEATS"]),
            sidecar=json.loads(p["VALIDATE_SIDECAR"]),
        )
        assert levels == [225] and len(exp["sidecars"]) == 1
        rates[name] = exp["sidecars"][0]["rate_per_s"]
    assert rates == {"one-l4-embed-sidecar": 0.2, "one-l4-embed-sidecar-stress": 20.0}


# ---- VLM, a third model on the LLM's GPU (VALIDATE_SIDECAR kind vlm, plans one-l4-embed-vlm-sidecar*) ----


def test_vlm_sidecar_becomes_a_multimodal_sglang_engine_with_its_load_settings():
    (side,) = steps.sidecar_settings(VLM, SIDE_EXP, 0.75)
    assert side["kind"] == "vlm" and side["model"] == "qwen3-vl-4b-fp8" and side["engine"] == "sglang-default"
    flags = side["engine_args"]
    assert "is-embedding" not in flags and flags["mem-fraction-static"] == 0.40
    assert flags["disable-radix-cache"] and flags["mm-attention-backend"] == "triton_attn"
    assert flags["context-length"] >= 1024 + 200 + 300  # one image + the text + the answer
    assert (side["max_tokens"], side["image_px"], side["rate_per_s"]) == (300, 1024, 0.05)  # defaults


def test_embedding_plus_vlm_list_keeps_the_order_and_checks_the_three_way_memory_split():
    both = [SIDECAR, VLM]
    exp, _ = steps.build_validation(
        SIDE_EXP, SIDE_CAP, engine_args={"mem-fraction-static": 0.75}, sidecar=both
    )
    assert [s["kind"] for s in exp["sidecars"]] == ["embedding", "vlm"]  # started in this order, the LLM last
    assert "max_tokens" not in exp["sidecars"][0]
    # 0.88 x 0.60 x 0.25 = 0.132 free >= 0.12; an LLM at 0.80 leaves 0.106
    with pytest.raises(ValueError, match="leave 0.106"):
        steps.build_validation(SIDE_EXP, SIDE_CAP, engine_args={"mem-fraction-static": 0.8}, sidecar=both)


def test_vlm_sidecar_plans_are_drafts_on_the_25a_config_with_both_sidecars():
    import json

    root = Path(__file__).parents[3]
    ref = steps.load_plan("one-l4-embed-sidecar")
    vlm_rates = {}
    for name, session, seeds in (
        ("one-l4-embed-vlm-sidecar", "25c", [1, 2, 3]),
        ("one-l4-embed-vlm-sidecar-stress", "25d", [1]),
    ):
        plan, text = steps.load_plan(name), (root / f"configs/plans/{name}.yaml").read_text()
        assert "DRAFT, NOT RUN" in text.splitlines()[0] and "DO NOT run before the owner says so" in text
        p = plan["params"]
        assert plan["session_no"] == session and plan["deadline_guard"]
        assert plan["steps"] == ["record", "validate", "report", "push"]
        for key in ("VALIDATE_FROM", "VALIDATION_MEASURE_S"):
            assert p[key] == ref["params"][key]  # the 25a LLM config
        # same flags but the LLM share 0.60: 0.75 ran out of memory in the first 25c run (note 26)
        assert json.loads(p["VALIDATE_ENGINE_ARGS"]) == {
            **json.loads(ref["params"]["VALIDATE_ENGINE_ARGS"]),
            "mem-fraction-static": 0.60,
        }
        assert "VALIDATE_USERS" not in p and "VALIDATE_SEARCH" not in p
        assert json.loads(p["VALIDATE_REPEATS"]) == {"levels": [225], "seeds": seeds}
        exp, levels = steps.build_validation(
            SIDE_EXP,
            SIDE_CAP,
            engine_args=json.loads(p["VALIDATE_ENGINE_ARGS"]),
            repeats=json.loads(p["VALIDATE_REPEATS"]),
            sidecar=json.loads(p["VALIDATE_SIDECAR"]),
        )
        emb, vlm = exp["sidecars"]
        assert levels == [225] and json.loads(p["VALIDATE_SIDECAR"])[0] == json.loads(
            ref["params"]["VALIDATE_SIDECAR"]
        )
        assert emb["rate_per_s"] == 0.2 and vlm["kind"] == "vlm" and vlm["image_px"] == 1024
        vlm_rates[name] = vlm["rate_per_s"]
    assert vlm_rates == {"one-l4-embed-vlm-sidecar": 0.05, "one-l4-embed-vlm-sidecar-stress": 0.5}
    assert "ASSUMPTION" in (root / "configs/plans/one-l4-embed-vlm-sidecar.yaml").read_text()  # the rare rate


def test_earlier_sidecar_plans_still_pass_the_memory_check_unchanged():
    import json

    for name in ("one-l4-embed-sidecar", "one-l4-embed-sidecar-stress"):
        p = steps.load_plan(name)["params"]
        frac = json.loads(p["VALIDATE_ENGINE_ARGS"])["mem-fraction-static"]
        (side,) = steps.sidecar_settings(json.loads(p["VALIDATE_SIDECAR"]), SIDE_EXP, frac)
        assert side["kind"] == "embedding" and side["engine_args"]["is-embedding"]


def test_embed_break_point_plans_are_the_25b_twin_at_2_and_6_calls_per_s():
    import json

    root = Path(__file__).parents[3]
    ref = steps.load_plan("one-l4-embed-sidecar-stress")["params"]
    for name, session, rate in (
        ("one-l4-embed-sidecar-2cps", "25e", 2),
        ("one-l4-embed-sidecar-6cps", "25f", 6),
        ("one-l4-embed-sidecar-1cps", "25g", 1),
    ):
        plan, text = steps.load_plan(name), (root / f"configs/plans/{name}.yaml").read_text()
        assert "DRAFT, NOT RUN" in text.splitlines()[0] and "DO NOT run before the owner says so" in text
        assert plan["session_no"] == session and plan["deadline_guard"] and plan["time_cap_h"] == 0.6
        p = plan["params"]
        assert {k: v for k, v in p.items() if k != "VALIDATE_SIDECAR"} == {
            k: v for k, v in ref.items() if k != "VALIDATE_SIDECAR"
        }
        side = json.loads(p["VALIDATE_SIDECAR"])
        assert side == {**json.loads(ref["VALIDATE_SIDECAR"]), "rate_per_s": rate}


def test_one_l4_qwen3vl_text_is_the_24a_run_on_the_vl_weights():
    import json

    root = Path(__file__).parents[3]
    plan, ref = steps.load_plan("one-l4-qwen3vl-text"), steps.load_plan("one-l4-edge-seeds")
    text = (root / "configs/plans/one-l4-qwen3vl-text.yaml").read_text()
    assert "DRAFT, NOT RUN" in text.splitlines()[0] and "DO NOT run before the owner says so" in text
    p, b = plan["params"], ref["params"]
    assert p["VALIDATE_MODEL"] == "qwen3-vl-4b-fp8" and "VALIDATE_SIDECAR" not in p
    for key in ("VALIDATE_FROM", "VALIDATE_ENGINE_ARGS", "VALIDATION_MEASURE_S"):
        assert p[key] == b[key]  # the 24a config, only the model differs
    assert json.loads(p["VALIDATE_REPEATS"]) == {"levels": [225], "seeds": [1, 2, 3]}
    assert plan["session_no"] == "26a" and plan["deadline_guard"]


def test_qwen3vl_text_fix_plans_change_only_the_engine_side_of_26a():
    import json

    root = Path(__file__).parents[3]
    base = steps.load_plan("one-l4-qwen3vl-text")["params"]
    for name, session in (("one-l4-qwen3vl-text-piecewise", "26b"), ("one-l4-qwen3vl-text-vllm", "26c")):
        plan, text = steps.load_plan(name), (root / f"configs/plans/{name}.yaml").read_text()
        assert "DRAFT, NOT RUN" in text.splitlines()[0] and "DO NOT run before the owner says so" in text
        p = plan["params"]
        assert plan["session_no"] == session and plan["deadline_guard"]
        assert p["VALIDATE_MODEL"] == base["VALIDATE_MODEL"] and p["VALIDATE_FROM"] == base["VALIDATE_FROM"]
        assert json.loads(p["VALIDATE_REPEATS"]) == {"levels": [225], "seeds": [1]}
    sg = json.loads(steps.load_plan("one-l4-qwen3vl-text-piecewise")["params"]["VALIDATE_ENGINE_ARGS"])
    assert sg == {"chunked-prefill-size": 256, "cuda-graph-backend-prefill": "tc_piecewise"}
    vl = steps.load_plan("one-l4-qwen3vl-text-vllm")["params"]
    assert vl["VALIDATE_ENGINE"] == "vllm-default"
    args = json.loads(vl["VALIDATE_ENGINE_ARGS"])
    assert args["limit-mm-per-prompt.image"] == 0 and args["limit-mm-per-prompt.video"] == 0


# ---- VLM pool capacity search, image requests alone on one L4 (plans one-l4-vlm-capacity-*, note 28) ----


def test_vlm_capacity_plans_search_the_image_workload_on_sglang_and_vllm():
    import json

    root = Path(__file__).parents[3]
    for name, session in (("one-l4-vlm-capacity-sglang", "27a"), ("one-l4-vlm-capacity-vllm", "27b")):
        plan, text = steps.load_plan(name), (root / f"configs/plans/{name}.yaml").read_text()
        assert "DRAFT, NOT RUN" in text.splitlines()[0] and "DO NOT run before the owner says so" in text
        assert f"--plan {name} --session {session} --gpu L4 --hours 1.2" in text
        assert ": " not in plan["question"]
        assert plan["session_no"] == session and plan["deadline_guard"] and plan["time_cap_h"] == 1.2
        assert plan["steps"] == ["record", "validate", "report", "push"]
        p = plan["params"]
        assert p["VALIDATE_MODEL"] == "qwen3-vl-4b-fp8"
        assert p["VALIDATE_WORKLOAD"] == "workloads/specs/vlm-images.yaml"
        assert not {"VALIDATE_USERS", "VALIDATE_REPEATS", "VALIDATE_SIDECAR", "VALIDATE_REPLICAS"} & set(p)
        cfg = steps.search_settings(json.loads(p["VALIDATE_SEARCH"]), None)
        assert (cfg["start"], cfg["max_users"], cfg["rel_tol"], cfg["tiers"]) == (
            50,
            1600,
            0.25,
            ["standard"],
        )
        assert cfg["below_start"] is False and cfg["deadline_stop"]
    sg = json.loads(steps.load_plan("one-l4-vlm-capacity-sglang")["params"]["VALIDATE_ENGINE_ARGS"])
    assert sg["mm-attention-backend"] == "triton_attn" and sg["context-length"] == 8192
    assert "VALIDATE_ENGINE" not in steps.load_plan("one-l4-vlm-capacity-sglang")["params"]
    vp = steps.load_plan("one-l4-vlm-capacity-vllm")["params"]
    va = json.loads(vp["VALIDATE_ENGINE_ARGS"])
    assert vp["VALIDATE_ENGINE"] == "vllm-default" and va["max-model-len"] == 8192
    assert (va["limit-mm-per-prompt.image"], va["limit-mm-per-prompt.video"]) == (1, 0)  # dotted, as plan 26c


def test_below_start_reaches_the_experiment_only_when_false():
    base = {"start": 50, "max_users": 100}
    assert "below_start" not in steps.search_settings(base)
    assert "below_start" not in steps.search_settings({**base, "below_start": True})
    assert steps.search_settings({**base, "below_start": False})["below_start"] is False


def test_validate_workload_replaces_the_experiment_workload_and_is_checked():
    lit = {**TEMPLATE, "workload": "workloads/specs/assistant-mix.yaml"}
    search = {"start": 50, "max_users": 1600, "below_start": False}
    exp, levels = steps.build_validation(
        lit, CAP450, search=search, model="qwen3-vl-4b-fp8", workload="workloads/specs/vlm-images.yaml"
    )
    assert exp["workload"] == "workloads/specs/vlm-images.yaml" and exp["model"] == "qwen3-vl-4b-fp8"
    assert levels == [50] and exp["search"]["below_start"] is False
    assert steps.build_validation(lit, CAP450, search=search)[0]["workload"] == lit["workload"]  # unset
    with pytest.raises(ValueError, match="VALIDATE_WORKLOAD"):
        steps.build_validation(lit, CAP450, search=search, workload="workloads/specs/missing.yaml")


def test_dry_workload_keeps_the_classes_and_fixes_a_short_think_time():
    root = Path(__file__).parents[3]
    dry = steps.dry_workload((root / "workloads/specs/vlm-images.yaml").read_text())
    assert dry["think"] == {"fixed_s": steps.DRY_THINK_S} and list(dry["classes"]) == ["vlm"]
    assert dry["classes"]["vlm"]["out_tok"] == steps.DRY_OUT_TOK and dry["classes"]["vlm"]["first_tok"] == 200


# ---- embedding capacity alone on one L4 (plans one-l4-embed-capacity-*, PROBE_MODE embedding, note 29) ----


def test_embed_capacity_plans_probe_the_embedding_model_alone_on_sglang_and_vllm():
    import yaml

    root = Path(__file__).parents[3]
    for name, session in (("one-l4-embed-capacity-sglang", "28a"), ("one-l4-embed-capacity-vllm", "28b")):
        plan, text = steps.load_plan(name), (root / f"configs/plans/{name}.yaml").read_text()
        assert "DRAFT, NOT RUN" in text.splitlines()[0] and "DO NOT run before the owner says so" in text
        assert f"--account backup session --plan {name} --session {session} --gpu L4 --hours 0.6" in text
        assert ": " not in plan["question"]
        assert plan["session_no"] == session and plan["deadline_guard"] and plan["time_cap_h"] == 0.6
        assert plan["steps"] == ["record", "probe", "report", "push"] and plan["dry_skip"] == ["record"]
        p = plan["params"]
        assert p["PROBE_MODE"] == "embedding"
        exp = yaml.safe_load((root / p["PROBE_EXP"]).read_text())
        assert exp["model"] == "qwen3-embedding-0.6b" and exp["probe"]["concurrency"] == [
            1,
            2,
            4,
            8,
            16,
            32,
            64,
            128,
            256,
        ]
        req = exp["embed"]["requests"]
        assert (req["single"]["inputs"], req["single"]["tokens"]) == (1, 512)
        assert (req["batch"]["inputs"], req["batch"]["tokens"]) == (32, 512)
        assert exp["embed"]["limit_p95_ms"] == 100
        n_levels = len(exp["probe"]["concurrency"]) + len(req["batch"]["concurrency"])
        level_s = exp["probe"]["warmup_s"] + exp["probe"]["max_measure_s"]
        assert n_levels * level_s < 20 * 60  # the whole ladder < 20 min
    sg = yaml.safe_load((root / "configs/experiments/embed-capacity-sglang.yaml").read_text())
    (args,) = sg["variants"].values()
    assert sg["engine"] == "sglang-default" and args["is-embedding"] and args["disable-radix-cache"]
    assert args["context-length"] == 2048 and args["max-prefill-tokens"] >= 32 * 513
    assert "PROBE_ENGINE" not in steps.load_plan("one-l4-embed-capacity-sglang")["params"]
    assert steps.load_plan("one-l4-embed-capacity-vllm")["params"]["PROBE_ENGINE"] == "vllm"
    vl = yaml.safe_load((root / "configs/experiments/embed-capacity-vllm.yaml").read_text())
    (va,) = vl["variants"].values()
    assert vl["engine"] == "vllm-default" and (va["runner"], va["convert"]) == ("pooling", "embed")
    assert va["enable-prefix-caching"] is False and va["no-enable-prefix-caching"] is True
    assert va["max-model-len"] == 2048 and va["max-num-batched-tokens"] >= 32 * 513


def test_validation_telemetry_is_off_unless_asked_and_checked_on_the_laptop():
    cap = {"tiers": [{"tier": "standard", "users_mean_z": 100.0}]}
    assert "telemetry" not in steps.build_validation({"name": "b"}, cap)[0]
    assert "telemetry" not in steps.build_validation({"name": "b"}, cap, telemetry="0")[0]
    on = steps.build_validation({"name": "b"}, cap, telemetry="1")[0]["telemetry"]
    assert on == {"interval_s": 1.0, "noise_gate": True, "idle_util_max_pct": 5.0, "idle_s": 5.0}
    tuned = steps.build_validation({"name": "b"}, cap, telemetry='{"interval_s": 2, "noise_gate": false}')[0]
    assert tuned["telemetry"]["interval_s"] == 2 and tuned["telemetry"]["noise_gate"] is False
    with pytest.raises(ValueError, match="VALIDATE_TELEMETRY"):
        steps.build_validation({"name": "b"}, cap, telemetry='{"every": 1}')

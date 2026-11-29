"""Plans of the shared 2x L40S lab box (E1-E4, docs/research/l40s-box/research_report.md). Contract:
same engine config as the Modal L40S runs they are compared with, parity levels = levels Modal
measured, layouts as on L4, every spec valid, bounded, no push (results come back with `make box ARGS=pull`).
No processes."""

import json
from pathlib import Path

import pytest
from script_loader import load_script

from measure import side_channel
from shared.config import plan_path

steps = load_script("ops/plan_steps")
PLANS = ["l40s-box-parity", "l40s-box-length", "l40s-box-tp2", "l40s-box-pd"]


@pytest.mark.parametrize("name", PLANS)
def test_every_box_plan_uses_the_modal_l40s_engine_config_and_never_pushes(name):
    plan, modal = steps.load_plan(name), steps.load_plan("capacity-l40s-sglang")
    p = plan["params"]
    assert plan["name"] == name and plan["session_no"].startswith("40")
    assert plan["steps"][:2] == ["record", "validate"] and "push" not in plan["steps"] + plan["final_steps"]
    assert plan["deadline_guard"] and plan["time_cap_h"] <= 3.0
    assert p["VALIDATE_FROM"] == modal["params"]["VALIDATE_FROM"]
    assert p["VALIDATION_MEASURE_S"] == modal["params"]["VALIDATION_MEASURE_S"] == 600
    args = json.loads(p["VALIDATE_ENGINE_ARGS"])
    modal_args = json.loads(modal["params"]["VALIDATE_ENGINE_ARGS"])
    assert args["chunked-prefill-size"] == modal_args["chunked-prefill-size"]


def test_parity_measures_levels_modal_measured_on_one_gpu():
    p = steps.load_plan("l40s-box-parity")["params"]
    modal_known = json.loads(steps.load_plan("capacity-l40s-sglang")["params"]["VALIDATE_SEARCH"])["known"]
    levels = json.loads(p["VALIDATE_REPEATS"])["levels"]
    # 1434 = the standard edge of run 10a
    assert 1350 in levels and str(1350) in modal_known and 1434 in levels
    assert "VALIDATE_REPLICAS" not in p and "tp-size" not in json.loads(p["VALIDATE_ENGINE_ARGS"])
    steps.repeat_settings(json.loads(p["VALIDATE_REPEATS"]))  # valid spec


def test_length_layout_is_the_l4_winner_on_two_gpus():
    p, l4 = steps.load_plan("l40s-box-length")["params"], steps.load_plan("two-l4-length")["params"]
    assert json.loads(p["VALIDATE_REPLICAS"]) == json.loads(l4["VALIDATE_REPLICAS"])
    s = steps.search_settings(json.loads(p["VALIDATE_SEARCH"]))
    assert s  # valid spec
    assert json.loads(p["VALIDATE_SEARCH"])["start"] > 1434  # starts above one L40S's edge


def test_tp2_layout_matches_the_l4_tp2_flags():
    p, l4 = steps.load_plan("l40s-box-tp2")["params"], steps.load_plan("two-l4-tp2")["params"]
    assert json.loads(p["VALIDATE_ENGINE_ARGS"]) == json.loads(l4["VALIDATE_ENGINE_ARGS"])
    steps.search_settings(json.loads(p["VALIDATE_SEARCH"]))


def test_pd_layout_matches_the_l4_pd_spec():
    p, l4 = steps.load_plan("l40s-box-pd")["params"], steps.load_plan("two-l4-pd")["params"]
    assert json.loads(p["VALIDATE_REPLICAS"]) == json.loads(l4["VALIDATE_REPLICAS"])
    s = steps.replica_settings(json.loads(p["VALIDATE_REPLICAS"]))
    assert s["policy"] == "pd" and s["gpus"] == [0, 1]


# ---- other engines (Modal L40S: vLLM 9b / 10b, TRT-LLM budget 2048 30e hold U 1518 where SGLang fails) ----
ENGINE_PLANS = {  # plan -> the Modal plan whose engine config it must copy
    "l40s-box-parity-vllm": "capacity-l40s-vllm",
    "l40s-box-length-vllm": "capacity-l40s-vllm",
    "l40s-box-parity-trtllm": "trtllm-l40s-2048",
    "l40s-box-length-trtllm": "trtllm-l40s-2048",
}


@pytest.mark.parametrize("name", sorted(ENGINE_PLANS))
def test_engine_plans_copy_the_modal_engine_config_and_never_push(name):
    plan, modal = steps.load_plan(name), steps.load_plan(ENGINE_PLANS[name])
    p, m = plan["params"], modal["params"]
    assert plan["name"] == name and plan["session_no"].startswith("40")
    assert "push" not in plan["steps"] + plan["final_steps"]
    assert plan["deadline_guard"] and plan["time_cap_h"] <= 3.0
    assert p["VALIDATE_ENGINE"] == m["VALIDATE_ENGINE"]
    assert json.loads(p["VALIDATE_ENGINE_ARGS"]) == json.loads(m["VALIDATE_ENGINE_ARGS"])
    assert p["VALIDATE_FROM"] == m["VALIDATE_FROM"] and p["VALIDATION_MEASURE_S"] == 600


def test_vllm_parity_measures_levels_modal_measured():
    p = steps.load_plan("l40s-box-parity-vllm")["params"]
    levels = json.loads(p["VALIDATE_REPEATS"])["levels"]
    assert levels == [450, 1350, 1518]  # warm level first as in 9b (450, 900, 1350); 9b 0.985, 10b 0.959
    assert "VALIDATE_REPLICAS" not in p
    steps.repeat_settings(json.loads(p["VALIDATE_REPEATS"]))


def test_trtllm_parity_replays_30e_seed_0_after_a_smoke_gate():
    plan = steps.load_plan("l40s-box-parity-trtllm")
    p = plan["params"]
    assert plan["steps"][:3] == ["record", "smoke", "validate"]
    assert p["VALIDATE_USERS"] == "450,1350,1518"  # warm level, then 30e seed 0 (0.950 / 0.933)
    assert p["SMOKE_MODELS"] == "qwen3-4b-fp8" and float(p["SMOKE_MAX_TPOT_S"]) == 0.05


@pytest.mark.parametrize("name", ["l40s-box-length-vllm", "l40s-box-length-trtllm"])
def test_two_gpu_engine_plans_use_the_sglang_length_layout(name):
    p, sg = steps.load_plan(name)["params"], steps.load_plan("l40s-box-length")["params"]
    assert json.loads(p["VALIDATE_REPLICAS"]) == json.loads(sg["VALIDATE_REPLICAS"])
    s = json.loads(p["VALIDATE_SEARCH"])
    steps.search_settings(s)
    assert s["start"] >= 2 * 1350 and s["tiers"] == ["standard"]


def test_parity_plans_warm_the_engine_with_a_low_level_first():
    # Modal reached U 1350 after 450 and 900; a cold first level stalls TTFT for ~1 min on the box (40a, 40e)
    for name in ("l40s-box-parity", "l40s-box-parity-vllm"):
        p = steps.load_plan(name)["params"]
        assert json.loads(p["VALIDATE_REPEATS"])["levels"][0] == 450
    # 40g: TRT-LLM's first level stayed cold on a rerun too (disk caches warm), so it is not a disk effect
    assert steps.load_plan("l40s-box-parity-trtllm")["params"]["VALIDATE_USERS"].split(",")[0] == "450"


SEARCH_PLANS = ["l40s-box-length", "l40s-box-length-vllm", "l40s-box-length-trtllm", "l40s-box-tp2"]


@pytest.mark.parametrize("name", SEARCH_PLANS)
def test_search_plans_warm_up_past_the_cold_start(name):
    # 40c: TTFT p90 17 / 10 / 7 / 5 s in the first four 15 s buckets after the 30 s warm-up, then ~1 s
    assert float(steps.load_plan(name)["params"]["VALIDATE_WARMUP_S"]) >= 120


# ---- E3b (40i): is TP=2 slow because of the all-reduce over PCIe (no NVLink, no P2P)? ----
PCIE = "l40s-box-tp2-pcie"
STEPS_DIR = Path(steps.__file__).parent / "steps"


def test_tp2_pcie_keeps_the_40c_engine_config_at_fixed_levels():
    plan, tp2 = steps.load_plan(PCIE), steps.load_plan("l40s-box-tp2")
    p, t = plan["params"], tp2["params"]
    assert plan["name"] == PCIE and plan["session_no"] == "40i"
    assert plan["deadline_guard"] and "push" not in plan["steps"] + plan["final_steps"]
    assert json.loads(p["VALIDATE_ENGINE_ARGS"]) == json.loads(t["VALIDATE_ENGINE_ARGS"])
    assert p["VALIDATE_FROM"] == t["VALIDATE_FROM"] and p["VALIDATION_MEASURE_S"] == 600
    assert float(p["VALIDATE_WARMUP_S"]) >= 120  # 40c cold start
    # fixed levels: one L40S's standard edge and 40c's tp2 capacity; no search, no repeats
    assert [int(u) for u in p["VALIDATE_USERS"].split(",")] == [1434, 1702]
    assert "VALIDATE_SEARCH" not in p and "VALIDATE_REPEATS" not in p and "VALIDATE_REPLICAS" not in p


def test_tp2_pcie_arms_differ_only_by_custom_all_reduce():
    p = steps.load_plan(PCIE)["params"]
    base = json.loads(p["VALIDATE_ENGINE_ARGS"])
    arms = dict(steps.matrix_variants(json.loads(p["DYNAMO_VARIANTS"]), base))
    assert list(arms) == ["default", "no-custom-ar"]
    assert arms["default"] == base and arms["no-custom-ar"] == {**base, "disable-custom-all-reduce": True}
    # record checks the flag exists in this SGLang before any engine starts
    assert "disable-custom-all-reduce" in (STEPS_DIR / "record.sh").read_text()


def test_tp2_pcie_measures_the_collective_before_the_engines_and_every_step_exists():
    plan = steps.load_plan(PCIE)
    s = plan["steps"]
    assert s[0] == "record" and s.index("allreduce") < s.index("dynamo-matrix")
    assert set(plan["final_steps"]) <= set(s) and "allreduce" in plan["dry_skip"]
    for name in s:
        assert (STEPS_DIR / f"{name}.sh").is_file(), name
    sh = (STEPS_DIR / "allreduce.sh").read_text()
    assert (
        "engine_python sglang" in sh
        and "torch.distributed.run" in sh
        and "src/ops/box/allreduce_bench.py" in sh
    )
    assert "docker" not in sh and "nccl-tests" not in sh  # box disk budget


def test_tp2_pcie_fits_its_time_cap():
    plan = steps.load_plan(PCIE)
    p = plan["params"]
    levels = len(p["VALIDATE_USERS"].split(","))
    level_min = (float(p["VALIDATE_WARMUP_S"]) + float(p["VALIDATION_MEASURE_S"]) + 60) / 60  # + drain / ramp
    arm_min = 5 + levels * level_min  # TP=2 engine start (40c: ~4 min)
    arms = len(json.loads(p["DYNAMO_VARIANTS"]))
    total_min = 2 + 5 + arms * arm_min + 3  # record + allreduce + arms + reports
    assert plan["time_cap_h"] <= 1.5
    assert total_min <= plan["time_cap_h"] * 60 - plan["margin_s"] / 60


# ---- E5 (41a / 41b): is TensorRT-LLM's TPOT tail its token budget? (slide: inferred, not tested) ----
TAIL = ["l40s-box-trtllm-tail-a", "l40s-box-trtllm-tail-b"]
ROOT = Path(steps.__file__).parents[2]


def arm_minutes(p: dict, start_min: float) -> float:
    """One arm of a dynamo-matrix plan: engine start + every measured level (warm-up + window + ~1 min
    drain) + the wait for the GPU to empty."""
    if "VALIDATE_REPEATS" in p:
        r = json.loads(p["VALIDATE_REPEATS"])
        levels = len(r["levels"]) * len(r["seeds"])
    else:
        levels = len(p["VALIDATE_USERS"].split(","))
    level_min = (float(p["VALIDATE_WARMUP_S"]) + float(p["VALIDATION_MEASURE_S"]) + 60) / 60
    return start_min + levels * level_min + 1


def fits(plan: dict, arm_min: float, fixed_min: float) -> bool:
    """Every arm + the fixed steps fit inside time_cap_h - margin, and the cap is at most 3 h."""
    arms = len(json.loads(plan["params"]["DYNAMO_VARIANTS"]))
    total = fixed_min + arms * arm_min
    return plan["time_cap_h"] <= 3.0 and total <= plan["time_cap_h"] * 60 - plan["margin_s"] / 60


def check_arm_plan_shape(plan: dict) -> None:
    """Shared contract of the 41* plans: one-GPU arms through dynamo-matrix, the arm report, never a push."""
    p = plan["params"]
    assert plan["session_no"].startswith("41") and plan["deadline_guard"]
    assert "push" not in plan["steps"] + plan["final_steps"]
    assert plan["steps"][0] == "record" and plan["steps"][-3:] == ["dynamo-matrix", "arm-report", "report"]
    assert set(plan["final_steps"]) == {"arm-report", "report"} and "record" in plan["dry_skip"]
    assert float(p["VALIDATE_WARMUP_S"]) >= 120 and p["VALIDATION_MEASURE_S"] == 600  # box cold start
    assert "VALIDATE_REPLICAS" not in p and "tp-size" not in p["VALIDATE_ENGINE_ARGS"]  # one GPU
    assert p["VALIDATE_FROM"] == "results/runs/20261009-1254_session4_quant-cache"
    for s in plan["steps"]:
        assert (STEPS_DIR / f"{s}.sh").is_file(), s


@pytest.mark.parametrize("name", TAIL)
def test_trtllm_tail_plans_keep_the_40g_config_one_gpu_and_seed_0_levels(name):
    plan, parity = steps.load_plan(name), steps.load_plan("l40s-box-parity-trtllm")
    p, g = plan["params"], parity["params"]
    check_arm_plan_shape(plan)
    assert (
        plan["steps"] == ["record", "smoke", "dynamo-matrix", "arm-report", "report"]
        and "smoke" in plan["dry_skip"]
    )
    for key in (
        "VALIDATE_FROM",
        "VALIDATE_ENGINE",
        "VALIDATE_ENGINE_ARGS",
        "SMOKE_MODELS",
        "SMOKE_MAX_TPOT_S",
    ):
        assert p[key] == g[key], key
    assert p["VALIDATE_USERS"] == "450,1350"  # the 64 ms vs 35 ms observation of 40g, same seed-0 stream
    assert "VALIDATE_REPEATS" not in p


def test_trtllm_tail_arms_sweep_the_budget_and_chunked_prefill_with_a_2048_anchor_in_both_parts():
    arms = {}
    for name in TAIL:
        p = steps.load_plan(name)["params"]
        base = json.loads(p["VALIDATE_ENGINE_ARGS"])
        got = dict(steps.matrix_variants(json.loads(p["DYNAMO_VARIANTS"]), base))
        assert next(iter(got)) == "mnt2048" and got["mnt2048"] == base  # the anchor runs first in each part
        arms.update(got)
    assert sorted({a["max_num_tokens"] for a in arms.values()}) == [512, 1024, 2048, 4096]
    nochunk = arms["mnt2048-nochunk"]
    assert nochunk["max_num_tokens"] == 2048 and nochunk["llm_api_options"] == {
        "enable_chunked_prefill": False
    }
    assert all("llm_api_options" not in a for n, a in arms.items() if n != "mnt2048-nochunk")  # preset: on
    # the nochunk arm runs last of its part: if TRT-LLM refuses it, nothing else is lost
    assert json.loads(steps.load_plan(TAIL[1])["params"]["DYNAMO_VARIANTS"])[-1]["name"] == "mnt2048-nochunk"


def test_trtllm_tail_nochunk_arm_reaches_the_engine_options_file():
    import importlib.util

    import yaml

    spec = importlib.util.spec_from_file_location("engine_mod", ROOT / "src/measure/engine.py")
    eng = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eng)
    preset = yaml.safe_load((ROOT / "configs/engines/trtllm-default.yaml").read_text())
    p = steps.load_plan(TAIL[1])["params"]
    arms = dict(
        steps.matrix_variants(json.loads(p["DYNAMO_VARIANTS"]), json.loads(p["VALIDATE_ENGINE_ARGS"]))
    )
    opts = eng.llm_api_options(preset, arms["mnt2048-nochunk"])
    assert (
        opts["enable_chunked_prefill"] is False and opts["kv_cache_config"]["dtype"] == "fp8"
    )  # FP8 KV kept
    cmd = eng.build_command(preset, "py", "/m", 1, arms["mnt2048-nochunk"])
    assert cmd[cmd.index("--max_num_tokens") + 1] == "2048" and "--llm_api_options" not in cmd
    assert eng.llm_api_options(preset, arms["mnt2048"])["enable_chunked_prefill"] is True


@pytest.mark.parametrize("name", TAIL)
def test_trtllm_tail_parts_fit_their_time_cap(name):
    plan = steps.load_plan(name)
    # record 1 + smoke ~8 (one engine start + a few requests) + arm-report / report 3; TRT engine start ~6 min
    assert fits(plan, arm_minutes(plan["params"], start_min=6), fixed_min=1 + 8 + 3)


def test_arm_report_reads_every_arm_in_run_order():
    sh = (STEPS_DIR / "arm-report.sh").read_text()
    assert (
        "scripts/analysis/arm_compare.py" in sh and "matrix-variants" in sh and "report/arm-compare.md" in sh
    )


def test_matrix_waits_only_for_the_runs_own_gpus():
    # law-rag keeps embed + rerank on GPU 1: a one-GPU plan must not wait 120 s per arm for it
    assert '-i "$CUDA_VISIBLE_DEVICES"' in (STEPS_DIR / "dynamo-matrix.sh").read_text()


# ---- E6 (41c-41f): prefix cache on / off, 3 seeds (slide: "+9 points at a 14.9 % hit", 1 seed, L4) ----
PREFIX = {  # plan -> (engine, U)
    "l40s-box-prefix-sglang-a": ("sglang", 1350),
    "l40s-box-prefix-sglang-b": ("sglang", 1434),
    "l40s-box-prefix-vllm-a": ("vllm", 1350),
    "l40s-box-prefix-vllm-b": ("vllm", 1434),
}


def prefix_arms(name: str) -> dict[str, dict]:
    p = steps.load_plan(name)["params"]
    return dict(
        steps.matrix_variants(json.loads(p["DYNAMO_VARIANTS"]), json.loads(p["VALIDATE_ENGINE_ARGS"]))
    )


@pytest.mark.parametrize("name", sorted(PREFIX))
def test_prefix_plans_run_three_seeds_at_one_edge_level_per_part(name):
    plan = steps.load_plan(name)
    check_arm_plan_shape(plan)
    rep = json.loads(plan["params"]["VALIDATE_REPEATS"])
    steps.repeat_settings(rep)  # valid spec
    assert rep == {"levels": [PREFIX[name][1]], "seeds": [1, 2, 3]}  # seed 1 = the parity run's stream
    assert "VALIDATE_USERS" not in plan["params"] and "VALIDATE_SEARCH" not in plan["params"]


def test_prefix_parts_together_cover_1350_and_1434_per_engine():
    for engine in {e for e, _ in PREFIX.values()}:
        assert sorted(u for e, u in PREFIX.values() if e == engine) == [1350, 1434]


@pytest.mark.parametrize("name", [n for n, (e, _) in PREFIX.items() if e == "sglang"])
def test_sglang_prefix_arms_differ_only_by_the_radix_cache_and_report_hits(name):
    p, parity = steps.load_plan(name)["params"], steps.load_plan("l40s-box-parity")["params"]
    arms = prefix_arms(name)
    assert list(arms) == ["radix-on", "radix-off"]
    on, off = arms["radix-on"], arms["radix-off"]
    assert off == {**on, "disable-radix-cache": True}
    # the parity config + the cache report (cached_tokens -> level json prefix_hit)
    assert on == {**json.loads(parity["VALIDATE_ENGINE_ARGS"]), "enable-cache-report": True}
    assert "VALIDATE_ENGINE" not in p  # SGLang, the reused config's engine
    record = (STEPS_DIR / "record.sh").read_text()
    assert "*disable-radix-cache*" in record and "*enable-cache-report*" in record


@pytest.mark.parametrize("name", [n for n, (e, _) in PREFIX.items() if e == "vllm"])
def test_vllm_prefix_arms_turn_the_cache_really_off_and_keep_the_40e_config(name):
    import importlib.util

    import yaml

    p, parity = steps.load_plan(name)["params"], steps.load_plan("l40s-box-parity-vllm")["params"]
    assert p["VALIDATE_ENGINE"] == parity["VALIDATE_ENGINE"] == "vllm-default"
    arms = prefix_arms(name)
    assert list(arms) == ["prefix-on", "prefix-off"]
    assert arms["prefix-on"] == json.loads(parity["VALIDATE_ENGINE_ARGS"])
    spec = importlib.util.spec_from_file_location("engine_mod", ROOT / "src/measure/engine.py")
    eng = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eng)
    preset = yaml.safe_load((ROOT / "configs/engines/vllm-default.yaml").read_text())
    on = eng.build_command(preset, "py", "/m", 1, arms["prefix-on"])
    off = eng.build_command(preset, "py", "/m", 1, arms["prefix-off"])
    # V1 caches by default: the off arm must pass the negative flag, not just drop the positive one
    assert "--enable-prefix-caching" in on and "--no-enable-prefix-caching" not in on
    assert "--no-enable-prefix-caching" in off and "--enable-prefix-caching" not in off
    assert "--enable-prompt-tokens-details" in on and "--enable-prompt-tokens-details" in off  # prefix_hit


@pytest.mark.parametrize("name", sorted(PREFIX))
def test_prefix_parts_fit_their_time_cap(name):
    plan = steps.load_plan(name)
    start = 3 if PREFIX[name][0] == "sglang" else 9  # vLLM compiles + captures graphs (40e ~9 min)
    assert fits(plan, arm_minutes(plan["params"], start_min=start), fixed_min=1 + 2)


# ---- E7 (41g): FP8 KV vs bf16 KV, separated from FP8 weights (SGLang, 2 x 2 arms) ----
KV = "l40s-box-kv-dtype"


def test_matrix_variants_may_name_a_model_per_arm():
    spec = [{"name": "a", "args": {"x": 1}}, {"name": "b", "args": {}, "model": "qwen3-4b"}]
    assert steps.matrix_variants(spec, {"y": 2}) == [("a", {"y": 2, "x": 1}), ("b", {"y": 2})]
    assert steps.matrix_models(spec) == {"a": None, "b": "qwen3-4b"}
    with pytest.raises(ValueError, match="unknown model"):
        steps.matrix_models([{"name": "a", "model": "no-such-model"}])
    with pytest.raises(ValueError, match="only name"):
        steps.matrix_variants([{"name": "a", "weights": "x"}], {})


def test_matrix_variants_cli_prints_the_model_as_a_third_column(capsys):
    spec = '[{"name": "a", "args": {}}, {"name": "b", "args": {"k": 1}, "model": "qwen3-4b"}]'
    steps.main(["matrix-variants", spec, "--base-args", '{"c": 3}'])
    lines = capsys.readouterr().out.splitlines()
    assert lines == ['a\t{"c": 3}\t', 'b\t{"c": 3, "k": 1}\tqwen3-4b']
    sh = (STEPS_DIR / "dynamo-matrix.sh").read_text()
    assert "read -r name args model" in sh and 'VALIDATE_MODEL="${model:-${VALIDATE_MODEL:-}}"' in sh


def test_kv_dtype_plan_crosses_weights_and_kv_dtype_on_the_parity_config():
    plan = steps.load_plan(KV)
    p, parity = plan["params"], steps.load_plan("l40s-box-parity")["params"]
    check_arm_plan_shape(plan)
    assert plan["session_no"] == "41g" and "VALIDATE_ENGINE" not in p  # SGLang
    assert json.loads(p["VALIDATE_ENGINE_ARGS"]) == json.loads(parity["VALIDATE_ENGINE_ARGS"])
    spec = json.loads(p["DYNAMO_VARIANTS"])
    arms = dict(steps.matrix_variants(spec, json.loads(p["VALIDATE_ENGINE_ARGS"])))
    models = steps.matrix_models(spec)
    cells = {(models[n] or "qwen3-4b-fp8", a["kv-cache-dtype"]) for n, a in arms.items()}
    assert cells == {(w, kv) for w in ("qwen3-4b-fp8", "qwen3-4b") for kv in ("fp8_e4m3", "bf16")}
    # the reused config serves the FP8 checkpoint; bf16 arms run last (a missing download fails only them)
    from shared.config import read_yaml

    reused = read_yaml(ROOT / p["VALIDATE_FROM"] / "configs/capacity-best.yaml")
    assert reused["model"] == "qwen3-4b-fp8"
    assert [models[s["name"]] for s in spec] == [None, None, "qwen3-4b", "qwen3-4b"]
    rep = json.loads(p["VALIDATE_REPEATS"])
    steps.repeat_settings(rep)
    assert rep == {"levels": [1350, 1700], "seeds": [1]}  # first pass: 1 seed (40a's stream)


def test_kv_dtype_record_checks_the_bf16_kv_choice_and_the_bf16_model_is_fetchable():
    record = (STEPS_DIR / "record.sh").read_text()
    assert "bf16" in record and "kv-cache-dtype" in record
    from shared.config import read_yaml

    assert read_yaml(ROOT / "configs/models.yaml")["qwen3-4b"]["hf_id"] == "Qwen/Qwen3-4B-Instruct-2507"


def test_kv_dtype_plan_fits_its_time_cap():
    plan = steps.load_plan(KV)
    # SGLang start ~3 min (FP8) / ~4 min (bf16 weights, 8 GB to load): 4 for every arm
    assert fits(plan, arm_minutes(plan["params"], start_min=4), fixed_min=1 + 2)


# ---- 43b: routing arms on 2 SGLang replicas (balance vs reuse; the 17.9 % -> 30.6 % CPU simulation) ----
ROUTING = "l40s-box-routing"


def test_matrix_variants_may_carry_replicas_merged_over_the_base():
    spec = [{"name": "a", "args": {"x": 1}}, {"name": "b", "replicas": {"policy": "prefix_hash"}}]
    base = {"n": 2, "policy": "round_robin", "metrics_every_s": 5}
    assert steps.matrix_variants(spec, {"y": 2}) == [("a", {"y": 2, "x": 1}), ("b", {"y": 2})]
    assert steps.matrix_replicas(spec, base) == {
        "a": None,  # no replicas key: VALIDATE_REPLICAS stays as it is
        "b": {"n": 2, "policy": "prefix_hash", "metrics_every_s": 5},
    }
    with pytest.raises(ValueError, match="VALIDATE_REPLICAS"):  # a bad arm fails on the laptop
        steps.matrix_replicas([{"name": "c", "replicas": {"policy": "nope"}}], base)
    with pytest.raises(ValueError):
        steps.matrix_variants([{"name": "d", "replicas": {}, "other": 1}], {})


def test_matrix_variants_cli_keeps_the_model_column_when_replicas_follow(capsys):
    spec = '[{"name": "a", "replicas": {"policy": "prefix_hash"}}, {"name": "b", "model": "qwen3-4b"}]'
    steps.main(["matrix-variants", spec, "--base-args", "{}", "--base-replicas", '{"n": 2}'])
    lines = capsys.readouterr().out.splitlines()
    # bash `read` with IFS=tab collapses an empty field: "-" holds the empty model's place
    assert lines == ['a\t{}\t-\t{"n": 2, "policy": "prefix_hash"}', "b\t{}\tqwen3-4b"]
    sh = (STEPS_DIR / "dynamo-matrix.sh").read_text()
    assert "read -r name args model reps" in sh and '[ "$model" = "-" ] && model=""' in sh


def test_routing_keeps_the_40b_engine_config_plus_cache_report_and_metrics():
    plan, length = steps.load_plan(ROUTING), steps.load_plan("l40s-box-length")
    p, ln = plan["params"], length["params"]
    assert plan["name"] == ROUTING and plan["session_no"] == "43b"
    assert plan["deadline_guard"] and "push" not in plan["steps"] + plan["final_steps"]
    args = json.loads(p["VALIDATE_ENGINE_ARGS"])
    assert {k: v for k, v in args.items() if not k.startswith("enable-")} == json.loads(
        ln["VALIDATE_ENGINE_ARGS"]
    )
    assert args["enable-cache-report"] is True and args["enable-metrics"] is True
    assert p["VALIDATE_FROM"] == ln["VALIDATE_FROM"] and p["VALIDATION_MEASURE_S"] == 600
    assert float(p["VALIDATE_WARMUP_S"]) >= 120
    # fixed levels near the 2-replica edge (40b capacity 3223), one seed: no search, no repeats
    assert [int(u) for u in p["VALIDATE_USERS"].split(",")] == [2700, 3223]
    assert "VALIDATE_SEARCH" not in p and "VALIDATE_REPEATS" not in p
    base = json.loads(p["VALIDATE_REPLICAS"])
    assert base["n"] == 2 and base["metrics_every_s"] > 0
    steps.replica_settings(base)


def test_routing_arms_differ_only_by_the_router():
    p = steps.load_plan(ROUTING)["params"]
    spec, base = json.loads(p["DYNAMO_VARIANTS"]), json.loads(p["VALIDATE_REPLICAS"])
    engine = dict(steps.matrix_variants(spec, json.loads(p["VALIDATE_ENGINE_ARGS"])))
    assert (
        len({json.dumps(a, sort_keys=True) for a in engine.values()}) == 1
    )  # same engine flags in every arm
    arms = {k: steps.replica_settings(v) for k, v in steps.matrix_replicas(spec, base).items()}
    assert list(arms) == ["rr", "sticky", "length", "sglang-ca"]
    assert arms["rr"]["policy"] == "round_robin" and "router" not in arms["rr"]
    assert arms["sticky"]["policy"] == "prefix_hash"  # session-sticky: the conversation's first message
    length = json.loads(steps.load_plan("l40s-box-length")["params"]["VALIDATE_REPLICAS"])
    assert {k: arms["length"][k] for k in length} == length  # the 40b layout
    assert arms["sglang-ca"]["router"] == "sglang"
    for a in arms.values():  # every arm samples /metrics the same way
        assert a["metrics_every_s"] == base["metrics_every_s"] and a["n"] == 2 and a["gpus"] == [0, 1]


def test_routing_steps_exist_and_the_sglang_router_arm_is_checked_and_skippable():
    plan = steps.load_plan(ROUTING)
    s = plan["steps"]
    assert s[0] == "record" and s.index("dynamo-matrix") < s.index("routing-report")
    assert set(plan["final_steps"]) <= set(s) and "record" in plan["dry_skip"]
    for name in s:
        assert (STEPS_DIR / f"{name}.sh").is_file(), name
    record = (STEPS_DIR / "record.sh").read_text()
    assert "sglang_router.launch_router" in record and "enable-metrics" in record
    matrix = (STEPS_DIR / "dynamo-matrix.sh").read_text()
    assert "import sglang_router" in matrix and "arm skipped" in matrix
    assert "VALIDATE_REPLICAS" in matrix
    assert "sglang_router" in (STEPS_DIR / "_lib.sh").read_text()  # cleanup_engines kills our own router too


def test_routing_fits_its_time_cap():
    plan = steps.load_plan(ROUTING)
    p = plan["params"]
    levels = len(p["VALIDATE_USERS"].split(","))
    level_min = (float(p["VALIDATE_WARMUP_S"]) + float(p["VALIDATION_MEASURE_S"]) + 60) / 60  # + drain / ramp
    arm_min = 5 + levels * level_min  # two replicas load in parallel (40b: ~4 min) + GPU free wait
    arms = len(json.loads(p["DYNAMO_VARIANTS"]))
    total_min = 2 + arms * arm_min + 3  # record + arms + reports
    assert plan["time_cap_h"] <= 3.0
    assert total_min <= plan["time_cap_h"] * 60 - plan["margin_s"] / 60


# ---- 43a: the prefix-cache timing side channel (seminar claim), one GPU ----
SIDE = "l40s-box-side-channel"


def _side_spec():
    return side_channel.parse_spec(json.loads(steps.load_plan(SIDE)["params"]["SIDE_CHANNEL"]))


def test_side_channel_probes_the_asked_lengths_and_loads_on_the_box_engine_configs():
    plan, s = steps.load_plan(SIDE), _side_spec()
    assert plan["name"] == SIDE and plan["session_no"] == "43a"
    assert plan["deadline_guard"] and "push" not in plan["steps"] + plan["final_steps"]
    assert s.prefix_tokens == (8, 32, 128, 512) and s.loads == (0, 700, 1300)  # ~0 / 50 / 90 % of 1434
    assert s.secret_tokens > max(s.prefix_tokens)
    vllm, sglang = s.engine("vllm"), s.engine("sglang")
    # the box parity configs (40e vLLM, 40a SGLang) + a cache report on both (vllm-default has its own)
    parity_vllm, parity = (
        steps.load_plan("l40s-box-parity-vllm")["params"],
        steps.load_plan("l40s-box-parity")["params"],
    )
    assert vllm["engine"] == parity_vllm["VALIDATE_ENGINE"]
    assert vllm["engine_args"] == json.loads(parity_vllm["VALIDATE_ENGINE_ARGS"])
    assert sglang["engine_args"] == {
        **json.loads(parity["VALIDATE_ENGINE_ARGS"]),
        "enable-cache-report": True,
    }
    assert vllm["defences"] == ["none", "cache_salt"] and sglang["defences"] == ["none"]
    assert plan["params"]["VALIDATE_FROM"] == parity["VALIDATE_FROM"]


def test_side_channel_header_states_the_ethics_scope_and_the_run_command():
    text = plan_path(SIDE).read_text()
    assert "ETHICS" in text and "our own local engine" in text and "SYNTHETIC" in text
    assert 'make box ARGS="session --plan l40s-box-side-channel --session 43a --gpus 0 --hours 1.75"' in text


def test_side_channel_steps_exist_and_the_step_drives_the_cli():
    plan = steps.load_plan(SIDE)
    for name in plan["steps"]:
        assert (STEPS_DIR / f"{name}.sh").is_file(), name
    sh = (STEPS_DIR / "side-channel.sh").read_text()
    assert "cli side_channel" in sh and "side-channel-engines" in sh and "cleanup_engines" in sh
    assert "pkill" not in sh  # shared box: only our own PIDs (cleanup_engines → kill_own)
    assert "side-channel" in steps.QUANT_STEP_MIN  # time-left knows the step


def test_side_channel_fits_its_time_cap_even_when_every_level_hits_its_cap():
    plan, s = steps.load_plan(SIDE), _side_spec()
    start_min = {"vllm": 6, "sglang": 4}  # cold starts on the box (40e / 40a)
    level_cap_min = (s.warmup_s + s.probe_s + 60) / 60  # the CLI's own bound per level (+ load start / drain)
    total = 1 + 2  # record + report
    for e in s.engines:
        total += start_min[e["name"]] + 1 + len(s.loads) * level_cap_min  # + the salt self-check
    assert plan["time_cap_h"] <= 2.0  # the task: one GPU, ~1-2 h
    assert total <= plan["time_cap_h"] * 60 - plan["margin_s"] / 60


def test_dynamo_matrix_arms_do_not_share_stdin_with_the_variant_list():
    # 41a/41b (2026-11-28): TensorRT-LLM read the rest of $VARIANTS from stdin, so only the first arm ran
    text = (ROOT / "scripts/ops/steps/dynamo-matrix.sh").read_text()
    assert "bash scripts/ops/steps/validate.sh </dev/null" in text


# ---- 44a/44b: Qwen3-30B-A3B (MoE) on both L40S vs the 4B in the same layouts (40c, 40b) ----
MOE = {"l40s-box-moe-tp2": "l40s-box-tp2", "l40s-box-moe-length": "l40s-box-length"}


@pytest.mark.parametrize("name", sorted(MOE))
def test_moe_plans_copy_the_4b_two_gpu_layout_and_only_swap_the_model(name):
    plan, base = steps.load_plan(name), steps.load_plan(MOE[name])
    p, b = plan["params"], base["params"]
    assert plan["session_no"].startswith("44") and "push" not in plan["steps"] + plan["final_steps"]
    assert p["VALIDATE_MODEL"] == "qwen3-30b-a3b-fp8" and "VALIDATE_MODEL" not in b
    assert {k: v for k, v in p.items() if k not in ("VALIDATE_MODEL", "VALIDATE_SEARCH")} == {
        k: v for k, v in b.items() if k != "VALIDATE_SEARCH"
    }
    s, bs = json.loads(p["VALIDATE_SEARCH"]), json.loads(b["VALIDATE_SEARCH"])
    steps.search_settings(s)
    assert s["tiers"] == bs["tiers"] and s["rel_tol"] == bs["rel_tol"] and s["max_users"] == bs["max_users"]
    assert plan["deadline_guard"] and plan["time_cap_h"] <= 3.0


def test_moe_plans_name_their_setup_and_two_gpu_run_commands():
    for name, sess in (("l40s-box-moe-tp2", "44a"), ("l40s-box-moe-length", "44b")):
        text = plan_path(name).read_text()
        assert "Qwen/Qwen3-30B-A3B-Instruct-2507-FP8" in text
        assert f'make box ARGS="session --plan {name} --session {sess} --gpus 0,1' in text

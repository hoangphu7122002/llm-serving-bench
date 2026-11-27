"""Plans of the shared 2x L40S lab box (E1-E4, docs/research/l40s-box/research_report.md). Contract:
same engine config as the Modal L40S runs they are compared with, parity levels = levels Modal
measured, layouts as on L4, every spec valid, bounded, no push (results come back with `make box ARGS=pull`).
No processes."""

import json

import pytest
from script_loader import load_script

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

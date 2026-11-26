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

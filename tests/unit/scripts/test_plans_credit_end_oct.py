"""End-of-October Modal batch (Step 189): plans trtllm-l4-b2048 (34a, plan item 1.2) and one-l4-soak-200
(34b, item 3.3). The plans build valid validation experiments, carry telemetry, and their hard caps fit the
4.5 USD budget. Pure: nothing runs."""

import json
from pathlib import Path

import pytest
import yaml
from script_loader import load_script

from measure.search import level_estimate_s
from shared.config import plan_path

steps = load_script("ops/plan_steps")

ROOT = Path(__file__).parents[3]
BASE = yaml.safe_load(
    (ROOT / "results/runs/20261009-1254_session4_quant-cache/configs/capacity-best.yaml").read_text()
)
CAP = {"tiers": [{"tier": "standard", "users_mean_z": 498.0}]}
TRT, SOAK = steps.load_plan("trtllm-l4-b2048"), steps.load_plan("one-l4-soak-200")
L4_CONTAINER_USD_PER_H = 0.80 + 4 * 0.0000131 * 3600 + 16 * 0.00000222 * 3600  # GPU + 4 CPU + 16 GiB = ~1.12
BUDGET_USD = 4.5


def built(plan):
    p = plan["params"]
    kw = {
        "measure_s": float(p["VALIDATION_MEASURE_S"]),
        "engine_args": json.loads(p["VALIDATE_ENGINE_ARGS"]),
        "repeats": json.loads(p["VALIDATE_REPEATS"]),
        "telemetry": p["VALIDATE_TELEMETRY"],
    }
    if "VALIDATE_ENGINE" in p:
        kw["engine"] = p["VALIDATE_ENGINE"]
    return steps.build_validation(BASE, CAP, **kw)


@pytest.mark.parametrize("plan", [TRT, SOAK], ids=["trtllm", "soak"])
def test_every_plan_records_telemetry_and_reuses_the_session4_config(plan):
    exp, _ = built(plan)
    assert plan["params"]["VALIDATE_TELEMETRY"] == "1" and exp["telemetry"]
    assert plan["params"]["VALIDATE_FROM"] == "results/runs/20261009-1254_session4_quant-cache"
    assert plan["deadline_guard"] and plan["final_steps"] == ["report", "push"]
    assert exp["search"]["deadline_stop"]  # a level that does not fit is skipped, not cut


def test_trtllm_reruns_the_l4_screen_with_budget_2048_around_the_sglang_edge():
    screen = steps.load_plan("trtllm-l4-screen")
    exp, levels = built(TRT)
    assert levels == [150, 225, 300] and exp["search"]["repeat_seeds"] == [1]
    assert exp["engine"] == "trtllm-default" and exp["engine_args"] == {"max_num_tokens": 2048}
    assert steps.engine_kind(TRT["params"]["VALIDATE_ENGINE"]) == "trtllm"
    for key in ("SMOKE_MODELS", "SMOKE_READY_S", "VALIDATION_MEASURE_S", "VALIDATE_FROM"):
        assert TRT["params"][key] == screen["params"][key]
    assert TRT["steps"] == screen["steps"] and "SMOKE_MAX_TPOT_S" not in TRT["params"]


def test_soak_is_one_60_minute_level_on_the_edge_seeds_config():
    edge = steps.load_plan("one-l4-edge-seeds")
    exp, levels = built(SOAK)
    assert levels == [200] and exp["search"]["measure_s"] == 3600
    assert SOAK["params"]["VALIDATE_ENGINE_ARGS"] == edge["params"]["VALIDATE_ENGINE_ARGS"]
    assert "VALIDATE_ENGINE" not in SOAK["params"]  # SGLang, as 24a


@pytest.mark.parametrize(("plan", "startup_s"), [(TRT, 15 * 60), (SOAK, 6 * 60)], ids=["trtllm", "soak"])
def test_every_level_fits_the_cap_after_startup(plan, startup_s):
    exp, levels = built(plan)
    per_level = level_estimate_s(exp["search"])
    # the LAST level must still start: startup + the earlier levels + this one + the plan's margin <= cap
    assert startup_s + len(levels) * per_level + plan["margin_s"] <= plan["time_cap_h"] * 3600


def test_both_hard_caps_together_stay_inside_the_budget():
    caps = TRT["time_cap_h"] + SOAK["time_cap_h"]
    assert caps * L4_CONTAINER_USD_PER_H <= BUDGET_USD
    for plan in (TRT, SOAK):  # the header states the cap that the launch command uses
        text = plan_path(plan['name']).read_text()
        assert f"--hours {plan['time_cap_h']}" in text and "MODAL_PROFILE=" in text
        assert "VALIDATE_TELEMETRY" in text

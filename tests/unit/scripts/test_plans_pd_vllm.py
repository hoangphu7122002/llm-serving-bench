"""Plans of vLLM prefill / decode disaggregation (note 19): two-l4-pd-vllm (#17a, capacity screen) and
pd-debug-vllm (#17b, the debug matrix). Contract: same levels / model / engine config as the plans they are
compared with, every variant a valid spec, the matrix step exists, cheap and bounded. No processes."""

import json
from pathlib import Path

from script_loader import load_script

from measure.domain.pd_vllm_matrix import variant_spec

ROOT = Path(__file__).parents[3]
steps = load_script("ops/plan_steps")


def test_two_l4_pd_vllm_plan_screens_the_same_levels_as_16a_on_the_vllm_1xl4_config():
    plan, sglang_pd = steps.load_plan("two-l4-pd-vllm"), steps.load_plan("two-l4-pd")
    p = plan["params"]
    assert plan["session_no"] == "17a" and plan["steps"] == ["record", "validate", "report", "push"]
    assert (
        plan["dry_skip"] == ["record"]
        and plan["final_steps"] == ["report", "push"]
        and plan["deadline_guard"]
    )
    assert plan["time_cap_h"] >= 1.6
    for key in ("VALIDATE_FROM", "VALIDATE_REPEATS", "VALIDATION_MEASURE_S"):
        assert p[key] == sglang_pd["params"][key], key
    vllm_1xl4 = steps.load_plan("final-l4-vllm")["params"]
    assert p["VALIDATE_ENGINE"] == vllm_1xl4["VALIDATE_ENGINE"] == "vllm-default"
    assert json.loads(p["VALIDATE_ENGINE_ARGS"]) == json.loads(vllm_1xl4["VALIDATE_ENGINE_ARGS"])
    s = steps.replica_settings(json.loads(p["VALIDATE_REPLICAS"]))
    assert (s["policy"], s["pd_protocol"], s["roles"], s["gpus"]) == (
        "pd",
        "vllm",
        ["prefill", "decode"],
        [0, 1],
    )
    assert s["kv_connector"] == "NixlPushConnector" and s["kv_load_failure_policy"] == "fail"  # vllm#52607


def test_pd_debug_vllm_plan_runs_the_matrix_in_one_short_session():
    plan = steps.load_plan("pd-debug-vllm")
    p = plan["params"]
    assert plan["session_no"] == "17b" and plan["steps"] == ["record", "pd-vllm-matrix", "report", "push"]
    assert (ROOT / "scripts" / "ops" / "steps" / "pd-vllm-matrix.sh").exists()
    assert plan["final_steps"] == ["report", "push"] and plan["deadline_guard"] and plan["time_cap_h"] <= 1.0
    assert (
        p["VALIDATE_ENGINE"] == "vllm-default"
        and p["VALIDATE_FROM"] == steps.load_plan("two-l4-pd")["params"]["VALIDATE_FROM"]
    )
    args = json.loads(p["VALIDATE_ENGINE_ARGS"])
    assert args.pop("enforce-eager") is True  # faster starts; the KV path is the same
    assert args == json.loads(steps.load_plan("two-l4-pd-vllm")["params"]["VALIDATE_ENGINE_ARGS"])
    assert p["VALIDATE_REPLICAS"] == steps.load_plan("two-l4-pd-vllm")["params"]["VALIDATE_REPLICAS"]


def test_every_matrix_variant_is_a_valid_vllm_pd_spec_and_the_key_ones_come_first():
    p = steps.load_plan("pd-debug-vllm")["params"]
    base = json.loads(p["VALIDATE_REPLICAS"])
    variants = json.loads(p["PD_MATRIX_VARIANTS"])
    names = list(variants)
    assert names[:2] == ["push", "pull"] and len(names) == len(set(names)) and len(names) <= 10
    seen = {}
    for name, ov in variants.items():
        spec, _ = variant_spec(base, ov)
        s = steps.replica_settings(spec)
        seen[name] = s
    connectors = {s["kv_connector"] for s in seen.values()}
    assert connectors == {"NixlPushConnector", "NixlConnector", "MooncakeConnector"}
    assert seen["push-no-ipc"]["engine_env"]["UCX_TLS"] == "^cuda_ipc"
    assert "cuda_ipc" in seen["push-ipc-only"]["engine_env"]["UCX_TLS"]
    assert seen["push-host-buf"]["kv_buffer_device"] == "cpu"
    assert seen["push-recompute"]["kv_load_failure_policy"] == "recompute"
    assert seen["push-lease120"]["kv_extra"] == {"kv_lease_duration": 120}
    assert seen["mooncake-tcp"]["kv_extra"] == {"mooncake_protocol": "tcp"}


def test_the_plans_flags_are_real_vllm_0_30_0_flags():
    """The flags the plans give vLLM are exactly these (EngineArgs of v0.30.0, verified in its arg_utils.py;
    the image check greps --help for them)."""
    from gateway.domain import role_engine_args

    s = steps.replica_settings(json.loads(steps.load_plan("pd-debug-vllm")["params"]["VALIDATE_REPLICAS"]))
    flags = {k for i in range(2) for k in role_engine_args(s, i)}
    flags |= set(json.loads(steps.load_plan("pd-debug-vllm")["params"]["VALIDATE_ENGINE_ARGS"]))
    assert flags == {"kv-transfer-config", "max-num-batched-tokens", "linear-backend", "enforce-eager"}


def test_plan_env_exports_the_matrix_params_for_the_step():
    env = steps.plan_env(steps.load_plan("pd-debug-vllm"))
    assert "PD_MATRIX_VARIANTS" in env and "PD_MATRIX_READY_S" in env and "SESSION_NO=17b" in env

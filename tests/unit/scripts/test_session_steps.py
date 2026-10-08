"""Config building from winner.json, the validation run and the FP8 gate."""

from script_loader import load_script

steps = load_script("session_steps")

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


def test_unknown_winner_is_an_error():
    import pytest

    with pytest.raises(KeyError):
        steps.build_configs({"variant": "nope"}, PROBE, TEMPLATE)


def test_validation_runs_once_at_the_predicted_u():
    cap = {"tiers": [{"tier": "strict", "users_mean_z": 5.0}, {"tier": "standard", "users_mean_z": 123.6}]}
    exp, u = steps.build_validation({"name": "b", "search": {"start": 4, "min_requests": 300}}, cap)
    assert u == 124
    assert exp["search"]["start"] == exp["search"]["max_users"] == 124
    assert "min_requests" not in exp["search"] and exp["name"] == "b-validate"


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
    assert steps.build_validation({"name": "b"}, cap)[1] == 3500
    exp, u = steps.build_validation({"name": "b"}, cap, measure_s=1, max_users=8)
    assert u == 8 and exp["search"]["measure_s"] == 1

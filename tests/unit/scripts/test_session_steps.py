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
    assert u == 124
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
    assert steps.build_validation({"name": "b"}, cap)[1] == 3500
    exp, u = steps.build_validation({"name": "b"}, cap, measure_s=1, max_users=8)
    assert u == 8 and exp["search"]["measure_s"] == 1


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
    monkeypatch.setattr(steps, "_engine", lambda d, name, *a, **k: _Engine(name, fail_ready=name == "fp8"))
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

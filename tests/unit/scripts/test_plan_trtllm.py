"""TensorRT-LLM trial (note 22): plan trtllm-l4-screen, the smoke step's pure helpers, the record / validate
hooks, and both vendors' setup (Lightning ENGINE=trtllm stage, Modal gated NGC image). No processes / GPU."""

import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from script_loader import load_script

ROOT = Path(__file__).parents[3]
steps = load_script("ops/plan_steps")
MODAL = ROOT / "scripts" / "vendors" / "modal"


def test_plan_screens_the_vllm_edge_levels_with_seed_1_on_the_same_config():
    plan = steps.load_plan("trtllm-l4-screen")
    p = plan["params"]
    assert plan["session_no"] == "19a"
    assert plan["steps"] == ["record", "smoke", "validate", "report", "push"]
    assert plan["dry_skip"] == ["record", "smoke"] and plan["final_steps"] == ["report", "push"]
    assert plan["deadline_guard"] and plan["time_cap_h"] <= 1.5
    vllm = steps.load_plan("final-l4-vllm")["params"]
    assert (
        p["VALIDATE_FROM"] == vllm["VALIDATE_FROM"]
        and p["VALIDATION_MEASURE_S"] == vllm["VALIDATION_MEASURE_S"]
    )
    assert json.loads(p["VALIDATE_REPEATS"]) == {"levels": [260, 320], "seeds": [1]}
    assert steps.engine_kind(p["VALIDATE_ENGINE"]) == "trtllm"
    assert json.loads(p["VALIDATE_ENGINE_ARGS"]) == {
        "max_num_tokens": 256
    }  # = vLLM max-num-batched-tokens 256
    assert p["SMOKE_MODELS"].split(",") == ["qwen3-4b-fp8", "qwen3-4b"]  # FP8 first, bf16 fallback
    head = (ROOT / "configs" / "plans" / "trtllm-l4-screen.yaml").read_text()
    assert "DO NOT run before the owner says" in head and "UNVERIFIED" in head and "gate" in head.lower()
    assert (ROOT / "scripts" / "ops" / "steps" / "smoke.sh").exists()


def test_plan_env_exports_the_smoke_params():
    env = steps.plan_env(steps.load_plan("trtllm-l4-screen"))
    assert "PLAN_STEPS='record smoke validate report push'" in env and "SMOKE_MODELS" in env


def test_validation_on_the_trtllm_preset_drops_the_sglang_flags(tmp_path):
    exp = {
        "name": "x",
        "model": "qwen3-4b-fp8",
        "engine": "sglang-default",
        "engine_args": {"attention-backend": "t"},
    }
    cap = {"tiers": [{"tier": "standard", "users_mean_z": 300}]}
    out, levels = steps.build_validation(
        exp, cap, engine="trtllm-default", engine_args={"max_num_tokens": 256},
        repeats={"levels": [260, 320], "seeds": [1]},
    )  # fmt: skip
    assert out["engine"] == "trtllm-default" and out["engine_args"] == {"max_num_tokens": 256}
    assert levels == [260, 320]


def test_single_stream_stats_are_ttft_and_mean_gap_after_the_first_token():
    s = steps.single_stream_stats(10.0, [10.5, 10.52, 10.54, 10.56])
    assert s == {"out_tokens": 4, "ttft_s": 0.5, "tpot_s": 0.02}
    assert steps.single_stream_stats(1.0, []) == {"out_tokens": 0, "ttft_s": None, "tpot_s": None}
    assert steps.single_stream_stats(1.0, [1.2])["tpot_s"] is None


def test_smoke_verdict_prefers_the_first_model_and_marks_the_fallback_base():
    models = ["qwen3-4b-fp8", "qwen3-4b"]
    v = steps.smoke_verdict({"qwen3-4b-fp8": {"ok": True}}, models)
    assert (v["ok"], v["model"], v["fallback"], v["overrides"]) == (True, "qwen3-4b-fp8", False, {})
    v = steps.smoke_verdict({"qwen3-4b-fp8": {"ok": False, "error": "x"}, "qwen3-4b": {"ok": True}}, models)
    assert v["fallback"] and v["overrides"] == {"_model": "qwen3-4b"}
    assert not steps.smoke_verdict({"qwen3-4b-fp8": {"ok": False}}, models)["ok"]
    # the validate step reads `overrides` as its base: the fallback swaps the weights only
    base = steps.apply_base({"name": "e", "model": "qwen3-4b-fp8", "engine_args": {"a": 1}}, v["overrides"])
    assert base["model"] == "qwen3-4b" and base["engine_args"] == {"a": 1}


def test_smoke_ok_reads_the_verdict(tmp_path):
    f = tmp_path / "smoke.json"
    f.write_text(json.dumps({"ok": True}))
    with pytest.raises(SystemExit) as e:
        steps.main(["smoke-ok", str(f)])
    assert e.value.code == 0
    f.write_text(json.dumps({"ok": False}))
    with pytest.raises(SystemExit) as e:
        steps.main(["smoke-ok", str(f)])
    assert e.value.code == 1
    with pytest.raises(SystemExit) as e:
        steps.main(["smoke-ok", str(tmp_path / "missing.json")])
    assert e.value.code == 1


def test_validate_and_record_only_change_for_a_smoke_file_or_a_trtllm_engine():
    """Other plans cannot break: the validate hook needs smoke.json (only the smoke step writes it), the
    record step's TensorRT-LLM branch needs a trtllm VALIDATE_ENGINE; cleanup kills a leftover server."""
    validate = (ROOT / "scripts" / "ops" / "steps" / "validate.sh").read_text()
    assert (
        '[ -f "$SESSION_DIR/smoke.json" ]' in validate and 'BASE_FILE="$SESSION_DIR/smoke.json"' in validate
    )
    record = (ROOT / "scripts" / "ops" / "steps" / "record.sh").read_text()
    assert "= trtllm ]; then KIND=trtllm" in record and "tensorrt_llm.commands.serve serve --help" in record
    assert "max_num_tokens" in record and "extra_llm_api_options" in record
    lib = (ROOT / "scripts" / "ops" / "steps" / "_lib.sh").read_text()
    assert "tensorrt_llm.commands.serve" in lib


def test_lightning_setup_has_a_separate_non_failing_trtllm_stage():
    s = (ROOT / "scripts" / "vendors" / "lightning" / "setup_studio.sh").read_text()
    assert "sglang | vllm | trtllm)" in s and 'TRTLLM_VERSION="${TRTLLM_VERSION:-1.3.0rc29}"' in s
    assert "download.pytorch.org/whl/cu130" in s and "libopenmpi-dev" in s
    assert "trtllm install FAILED" in s and "exit 3" in s


@pytest.fixture()
def app(monkeypatch):
    def load(trtllm: bool):
        stub = MagicMock()
        stub.is_local.return_value = True
        stub.App.return_value.function.return_value = lambda f: f  # decorators keep the plain function
        monkeypatch.setitem(sys.modules, "modal", stub)
        if trtllm:
            monkeypatch.setenv("BENCH_TRTLLM", "1")
        else:
            monkeypatch.delenv("BENCH_TRTLLM", raising=False)
        spec = importlib.util.spec_from_file_location(f"modal_app_trt_{trtllm}", MODAL / "app.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod, stub

    return load


def test_modal_trtllm_image_is_only_defined_when_asked(app):
    mod, stub = app(False)
    assert not hasattr(mod, "gpu_run_trtllm")
    assert not any("tensorrt-llm" in str(c) for c in stub.Image.from_registry.call_args_list)
    with pytest.raises(SystemExit):
        mod._remote("L4", "trtllm")
    assert (
        "BENCH_TRTLLM" not in mod.IMAGE_ENV and "ENGINE_PYTHON_TRTLLM" not in mod.IMAGE_ENV
    )  # main image untouched
    mod, stub = app(True)
    assert hasattr(mod, "gpu_run_trtllm")
    stub.Image.from_registry.assert_any_call(f"nvcr.io/nvidia/tensorrt-llm/release:{mod.TRTLLM_TAG}")
    assert mod.TRTLLM_ENV["ENGINE_PYTHON_TRTLLM"] == mod.TRTLLM_PY and "LD_LIBRARY_PATH" not in mod.TRTLLM_ENV


def test_modal_trtllm_check_reports_versions_import_shm_and_flags(app):
    mod, _ = app(False)
    cmd = mod._check_cmd("trtllm")
    assert "tensorrt_llm MISSING" in cmd and "trtllm import ok" in cmd and "/dev/shm" in cmd
    assert all(f in cmd for f in mod.TRTLLM_FLAGS) and "sglang.launch_server" not in cmd
    assert mod._check_cmd("sglang") == mod._check_cmd("sglang")  # unchanged path still builds


def test_modal_cli_sets_the_trtllm_gate_only_for_trtllm():
    spec = importlib.util.spec_from_file_location("modal_cli_trt", MODAL / "cli.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)

    def cmd(*argv):
        return cli.commands(cli.parse_args(list(argv)))[0]

    s = cmd("session", "--plan", "trtllm-l4-screen", "--session", "19a", "--id", "i", "--image", "trtllm")
    assert s[:2] == ["env", "BENCH_TRTLLM=1"] and s[-2:] == ["--image", "trtllm"]
    assert cmd("check", "--engine", "trtllm")[:2] == ["env", "BENCH_TRTLLM=1"]
    assert cmd("session", "--plan", "p", "--session", "1", "--id", "i")[0] == "modal"
    assert cmd("check")[0] == "modal"

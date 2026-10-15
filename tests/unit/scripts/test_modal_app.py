"""scripts/vendors/modal/app.py with `modal` stubbed: engine venvs, caches, check command."""

import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

HERE = Path(__file__).parents[3] / "scripts" / "vendors" / "modal"


@pytest.fixture()
def app(monkeypatch):
    stub = MagicMock()
    stub.is_local.return_value = True
    monkeypatch.setitem(sys.modules, "modal", stub)
    spec = importlib.util.spec_from_file_location("modal_app_under_test", HERE / "app.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_each_engine_kind_has_its_own_venv_and_env_var(app):
    assert app.ENGINE_PYTHONS == {"sglang": "/opt/sglang/bin/python", "vllm": "/opt/vllm/bin/python"}
    for kind, py in app.ENGINE_PYTHONS.items():  # _lib.sh engine_python reads ENGINE_PYTHON_<KIND>
        assert app.IMAGE_ENV[f"ENGINE_PYTHON_{kind.upper()}"] == py
    assert app.IMAGE_ENV["ENGINE_PYTHON"] == app.SGLANG_PY  # default stays SGLang


def test_compile_caches_live_on_the_cache_volume(app):
    for key in ("FLASHINFER_WORKSPACE_BASE", "TRITON_CACHE_DIR", "VLLM_CACHE_ROOT"):
        assert app.IMAGE_ENV[key].startswith(app.CACHE_DIR + "/")
    assert app.CACHE_DIR in app.GPU_VOLUMES and app.CACHE_DIR not in app.VOLUMES


def test_check_command_default_is_sglang_only(app):
    sg, vl = app._check_cmd("sglang"), app._check_cmd("vllm")
    assert "sglang" in sg and "/opt/vllm" not in sg
    assert "/opt/vllm/bin/python" in vl and "linear-backend" in vl and "sglang.launch_server" not in vl
    assert app._check_cmd("all") == f"{sg}; {vl}"


def test_requirements_pin_the_studio_engine_versions():
    req = (HERE / "vllm-requirements.txt").read_text().splitlines()
    assert "vllm==0.30.0" in req and "torch==2.13.0" in req and "flashinfer-python==0.6.18.post1" in req


def test_earlier_runs_are_mounted_without_their_heavy_files(app):
    # validate-vllm-triton reads VALIDATE_FROM = results/runs/<earlier run>/ (capacity-best, configs/)
    gitignore = (HERE.parents[2] / ".gitignore").read_text()
    for pattern in ("*.answers.parquet", "*.canary.jsonl", "*.server.log", "levels/*.parquet", "quality/raw"):
        assert pattern in gitignore and any(pattern in h for h in app.HEAVY_RUN_FILES)
    assert not any("capacity" in h or h.endswith(".json") or h.endswith(".yaml") for h in app.HEAVY_RUN_FILES)


def test_several_gpus_scale_cpu_and_ram_and_set_the_gpu_count(app):
    assert (app._gpu_count("L4"), app._gpu_count("L4:2"), app._gpu_name("L4:2")) == (1, 2, "L4")
    app._remote("L4:2")
    app.gpu_run.with_options.assert_called_with(gpu="L4:2", cpu=app.CPU * 2, memory=app.MEMORY_MB * 2)
    app._remote("L40S")
    app.gpu_run.with_options.assert_called_with(gpu="L40S", cpu=app.CPU, memory=app.MEMORY_MB)


def test_check_shows_how_the_gpus_are_linked(app):
    assert "nvidia-smi topo -m" in app._check_cmd("sglang")


def test_check_shows_whether_pd_disaggregation_can_run(app):
    """Plan two-l4-pd (note 17): Mooncake imports in the SGLang venv and the PD flags exist."""
    cmd = app._check_cmd("sglang")
    assert "from mooncake.engine import TransferEngine" in cmd and "disaggregation-transfer-backend" in cmd
    req = (HERE / "sglang-requirements.txt").read_text().splitlines()
    assert "sglang==0.5.20" in req and any(r.startswith("mooncake-transfer-engine==") for r in req)


def test_router_log_is_a_heavy_file(app):
    gitignore = (HERE.parents[2] / ".gitignore").read_text()
    assert "*.router.jsonl" in gitignore and any("router.jsonl" in h for h in app.HEAVY_RUN_FILES)


def test_nixl_is_a_late_layer_that_never_fails_the_build_and_check_reports_it(app):
    """Plan pd-debug-nixl (note 18): exact pins, --no-deps (the SGLang set stays as frozen), `|| echo` (a
    missing wheel must not break the image every other plan needs); `check` says nixl ok | MISSING."""
    src = (HERE / "app.py").read_text()
    assert all(p.count("==") == 1 for p in app.NIXL_PINS.split()) and "nixl-cu13==" in app.NIXL_PINS
    layer = next(ln for ln in src.splitlines() if "NIXL_PINS}" in ln)
    assert "--no-deps" in layer and "|| echo" in layer
    assert src.index("NIXL_PINS}") > src.index(
        "/opt/bench-src && UV_PROJECT_ENVIRONMENT"
    )  # after the heavy layers
    cmd = app._check_cmd("sglang")
    assert "from nixl._api import nixl_agent" in cmd and "nixl MISSING" in cmd


# ---- resume after a preemption -----------------------------------------------------------------------------
def test_session_env_turns_resume_on_with_one_launch_id(app):
    env = app._session_env("ID_session18e_p", "ID", "18e", 1.0, "abc")
    assert env["BENCH_RESUME"] == "1" and env["BENCH_LAUNCH_ID"] == "abc" and env["BENCH_HOURS"] == "1.0"
    assert env["SESSION_DIR"] == "/results/runs/ID_session18e_p"


def test_attempt_limit_is_the_cap_unless_this_launch_restarted(app, tmp_path):
    import json

    assert app._attempt_s(1.0, {}) == 3600  # flag unset (bench / check / probe): as before
    env = {"BENCH_RESUME": "1", "SESSION_DIR": str(tmp_path), "BENCH_LAUNCH_ID": "L"}
    assert app._attempt_s(1.0, env) == 3600  # first start: no resume.json yet
    (tmp_path / "resume.json").write_text(json.dumps({"launch_id": "L", "first_start": 1000.0}))
    assert app._attempt_s(1.0, env, now=1000.0 + 38 * 60) == 22 * 60  # restart: only what is left
    assert app._attempt_s(1.0, env, now=9999.0) == app.FINAL_GRACE_S  # past the cap: report + push only
    assert app._attempt_s(1.0, {**env, "BENCH_LAUNCH_ID": "other"}, now=9999.0) == 3600  # a new launch
    (tmp_path / "resume.json").write_text("{broken")
    assert app._attempt_s(1.0, env) == 3600


def test_a_failed_volume_commit_does_not_end_the_commit_loop(app, capsys):
    app.results_vol, app.cache_vol = MagicMock(), MagicMock()
    app.results_vol.commit.side_effect = [RuntimeError("boom"), None]
    stop = MagicMock()
    stop.wait.side_effect = [False, False, True]
    app._commit_every(1, stop)
    assert app.results_vol.commit.call_count == 2 and "volume commit failed" in capsys.readouterr().out


def test_session_spawns_the_run_so_a_sleeping_laptop_cannot_cancel_it():
    src = (HERE / "app.py").read_text()
    body = src[src.index("def session(") : src.index("def _session_env(")]
    assert (
        ".spawn(" in body and ".remote(" not in body
    )  # 24a / 25c: remote() calls were cancelled when the laptop slept

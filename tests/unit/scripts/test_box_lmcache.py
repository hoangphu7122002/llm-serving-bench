"""Optional LMCache in the box's vLLM venv (`make box ARGS="setup --engine lmcache"`, plan
l40s-box-vllm-offload-lmcache): the command it sends and the install script's rules. Nothing is run."""

import importlib.util
from pathlib import Path

import pytest

CLI = Path(__file__).parents[3] / "src" / "ops" / "box" / "cli.py"
SCRIPT = CLI.parent / "lmcache_setup.sh"


@pytest.fixture(scope="module")
def box():
    spec = importlib.util.spec_from_file_location("box_cli_lmcache", CLI)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def cfg(box):
    return box.load_backend("l40s-box")


def test_lmcache_setup_installs_into_the_existing_vllm_venv_under_the_resource_rules(box, cfg):
    remote = box.setup_cmd(cfg, "lmcache")[2]
    venv = f"{cfg['root']}/home/venvs/vllm"
    assert f"bash src/ops/box/lmcache_setup.sh {venv}" in remote
    assert box.resource_check(cfg) in remote and remote.index("exit 4") < remote.index("lmcache_setup.sh")
    assert "systemd-run --user --scope -p MemoryMax=32G bash src/ops/box/lmcache_setup.sh" in remote
    # it never rebuilds the vLLM venv, never syncs our own env (uv.lock stays untouched)
    assert "setup_studio.sh" not in remote and "uv sync" not in remote


def test_the_cli_accepts_the_lmcache_setup(box):
    assert box.parse_args(["setup", "--engine", "lmcache"]).engine == "lmcache"


def test_the_install_never_moves_a_pinned_package_and_fails_soft():
    sh = SCRIPT.read_text()
    assert "uv pip freeze" in sh and "--constraint" in sh  # every installed version pinned: lmcache only adds
    assert "--only-binary" in sh  # no CUDA build on the shared box (RAM, time)
    assert "lmcache-setup.txt" in sh and "unavailable" in sh  # the outcome the record step and the plan read
    assert "exit 0" in sh and "set -e" not in sh  # a failed install never fails the setup
    assert "sudo" not in sh and "uv.lock" not in sh and "uv sync" not in sh

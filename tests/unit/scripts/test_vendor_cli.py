"""Both vendors expose the same six verbs; each verb maps to the expected commands (nothing is run)."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).parents[3] / "scripts" / "vendors"
VERBS = ["setup", "check", "session", "status", "stop", "score"]


def load(vendor):
    spec = importlib.util.spec_from_file_location(f"{vendor}_cli", SCRIPTS / vendor / "cli.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("vendor", ["lightning", "modal"])
def test_help_lists_the_six_verbs(vendor):
    out = subprocess.run(
        [sys.executable, str(SCRIPTS / vendor / "cli.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert all(v in out for v in VERBS)


@pytest.mark.parametrize("vendor", ["lightning", "modal"])
def test_session_requires_plan_and_session_number(vendor):
    cli = load(vendor)
    with pytest.raises(SystemExit):
        cli.parse_args(["session", "--plan", "p"])
    a = cli.parse_args(["session", "--plan", "p", "--session", "4", "--id", "x"])
    assert (a.plan, a.session, a.id) == ("p", "4", "x")


def test_modal_verbs_map_to_app_entrypoints():
    cli = load("modal")

    def cmd(*argv):
        return cli.commands(cli.parse_args(list(argv)))[0]

    s = cmd(
        "session", "--plan", "quant-cache", "--session", "4", "--id", "i1", "--gpu", "L4:2", "--hours", "2"
    )
    assert s[:3] == ["modal", "run", "--detach"] and s[3].endswith("app.py::session")  # survives a laptop disconnect
    assert s[4:] == [
        "--plan",
        "quant-cache",
        "--session-no",
        "4",
        "--session-id",
        "i1",
        "--gpu",
        "L4:2",
        "--hours",
        "2.0",
    ]
    assert cmd("score", "--session", "4", "--id", "i1", "--plan", "p", "--reference", "base")[-4:] == [
        "--session",
        "runs/i1_session4_p",
        "--reference",
        "base",
    ]
    assert cmd("status") == ["modal", "app", "list"] and cmd("stop")[:3] == ["modal", "app", "stop"]
    assert cmd("setup")[2].endswith("::setup") and cmd("check")[2].endswith("::check")


def test_lightning_verbs_map_to_studio_and_scripts():
    cli = load("lightning")

    def cmd(*argv):
        return cli.commands(cli.parse_args(list(argv)))[0]

    assert cmd("--studio", "s", "stop")[-3:] == ["--studio", "s", "stop"]
    assert cmd("status")[-1] == "status"
    assert "setup_studio.sh" in cmd("setup")[-1] and "smoke_test.sh" in cmd("check")[-1]
    sc = cmd("score", "--run", "i1_session4_p", "--reference", "base")
    assert sc[1].endswith("modal/cli.py") and sc[2:] == [
        "score",
        "--run",
        "i1_session4_p",
        "--reference",
        "base",
    ]
    with pytest.raises(SystemExit):
        cli.parse_args(["session", "--plan", "p", "--session", "4", "--gpu", "L40S"])


def test_lightning_session_dry_run_end_to_end_with_stub_driver(tmp_path, monkeypatch):
    cli = load("lightning")
    driver = tmp_path / "driver.sh"
    driver.write_text('mkdir -p "$SESSION_DIR" && touch "$SESSION_DIR/DONE"\n')
    monkeypatch.chdir(tmp_path)  # relative SESSION_DIR lands here
    monkeypatch.syspath_prepend(str(cli.HERE))  # cli.main imports watch from here
    import watch

    monkeypatch.setattr(watch, "ROOT", tmp_path)
    rc = cli.main(
        ["session", "--plan", "demo", "--session", "7", "--id", "e2e", "--dry-run", "--driver", str(driver)]
    )
    assert rc == 0 and (tmp_path / "results/runs/e2e_session7_demo/DONE").exists()


@pytest.mark.parametrize("vendor", ["lightning", "modal"])
def test_score_needs_a_run_name_or_session_id_plan(vendor):
    cli = load(vendor)
    with pytest.raises(SystemExit):
        cli.parse_args(["score", "--session", "4", "--id", "i1"])
    assert cli.parse_args(["score", "--run", "i1_session4_p"]).run == "i1_session4_p"


def test_modal_check_engine_flag_and_l40s_session():
    cli = load("modal")

    def cmd(*argv):
        return cli.commands(cli.parse_args(list(argv)))[0]

    assert cmd("check")[3:] == ["--gpu", "L4"]  # default: exactly as before
    assert cmd("check", "--gpu", "L40S", "--engine", "all")[3:] == ["--gpu", "L40S", "--engine", "all"]
    assert cmd("session", "--plan", "p", "--session", "7b", "--id", "i", "--gpu", "L40S")[10:12] == [
        "--gpu",
        "L40S",
    ]
    with pytest.raises(SystemExit):
        cli.parse_args(["check", "--engine", "trt"])


def test_modal_session_env_becomes_one_json_arg():
    cli = load("modal")
    argv = ["session", "--plan", "p", "--session", "7b", "--id", "i", "--env", "VALIDATE_USERS=300,450"]
    argv += ["--env", 'VALIDATE_ENGINE_ARGS={"linear-backend": "triton"}']
    cmd = cli.commands(cli.parse_args(argv))[0]
    assert cmd[-2] == "--env-json"
    assert json.loads(cmd[-1]) == {
        "VALIDATE_USERS": "300,450",
        "VALIDATE_ENGINE_ARGS": '{"linear-backend": "triton"}',
    }
    assert "--env-json" not in cli.commands(cli.parse_args(argv[:7]))[0]
    with pytest.raises(SystemExit):
        cli.parse_args(argv[:7] + ["--env", "NOVALUE"])

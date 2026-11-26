"""cli.box_guard: the guard's entry point on the box (wait / watch / verdict), rule from the backend file."""

import json

import pytest

from cli import box_guard
from measure.box_guard import GuardRule


def test_the_backend_file_gives_the_rule():
    rule = box_guard.load_rule("l40s-box")
    assert isinstance(rule, GuardRule) and rule.idle_s == 30 and rule.persist_s == 10


def test_an_unknown_backend_fails_loudly():
    with pytest.raises(FileNotFoundError):
        box_guard.load_rule("no-such-box")


def test_verdict_command_writes_json_and_prints_the_label(tmp_path, capsys):
    samples = tmp_path / "box_guard.jsonl"
    row = {"t": 0, "gpus": [{"gpu_id": 0, "uuid": "GPU-0", "util_gpu": 1.0, "mem_used_mib": 1.0}],
           "apps": [], "ours": [], "load1": 0.0, "cores": 8}  # fmt: skip
    samples.write_text(json.dumps(row) + "\n")
    out = tmp_path / "box_guard.json"
    code = box_guard.main(["verdict", "--samples", str(samples), "--out", str(out), "--gpus", "0"])
    assert code == 0 and json.loads(out.read_text())["verdict"] == "clean"
    assert "clean" in capsys.readouterr().out


def test_wait_command_exits_3_when_the_box_stays_busy(monkeypatch):
    monkeypatch.setattr(box_guard, "wait_idle", lambda *a, **k: (False, ["gpu 0 util 95 % > 5"]))
    monkeypatch.setattr(box_guard, "BoxReader", lambda **k: None)
    assert box_guard.main(["wait", "--timeout-s", "1"]) == 3


def test_wait_command_exits_0_when_idle(monkeypatch):
    monkeypatch.setattr(box_guard, "wait_idle", lambda *a, **k: (True, []))
    monkeypatch.setattr(box_guard, "BoxReader", lambda **k: None)
    assert box_guard.main(["wait"]) == 0


def test_wait_passes_the_gpus_of_the_run_to_the_gate(monkeypatch):
    seen = {}
    monkeypatch.setattr(box_guard, "wait_idle", lambda *a, **k: (seen.update(k), (True, []))[1])
    monkeypatch.setattr(box_guard, "BoxReader", lambda **k: None)
    assert box_guard.main(["wait", "--timeout-s", "1", "--gpus", "0"]) == 0
    assert seen["gpus"] == {0}

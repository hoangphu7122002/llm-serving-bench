"""cli.answers on a real (fake-engine) probe run: answers + canary saved under load → one quality table."""

import json
import sys
from pathlib import Path

import yaml

from cli.answers import main
from cli.probe import run_probe

FAKE_ENGINE = str(Path(__file__).parents[2] / "fakes" / "fake_engine.py")


def test_answers_table_from_a_short_probe(tmp_path, capsys):
    spec = tmp_path / "spec.yaml"
    spec.write_text(
        "name: s\nclasses:\n  chat: {share: 1.0, first_tok: 20, out_tok: 12}\n"
        "turns: 1\nthink: {fixed_s: 30}\n"
    )
    exp = {
        "name": "answers-e2e",
        "model_path": "-",
        "engine": {
            "kind": "custom",
            "health": "/health",
            "command": [sys.executable, FAKE_ENGINE, "--port", "{port}"],
        },
        "workload": str(spec),
        "prompts": "words",
        "probe": {"concurrency": [2], "warmup_s": 0.2, "measure_s": 0.8, "start_spread_s": 0.05},
        "canary": {"every_s": 0.1, "max_tokens": 8},
        "variants": {"base": {"decode-s": "0.002"}, "other": {"decode-s": "0.002"}},
        "results_dir": str(tmp_path / "results"),
    }
    exp_path = tmp_path / "probe.yaml"
    exp_path.write_text(yaml.safe_dump(exp))
    run = Path(run_probe(exp_path, argv=["x"])["run_dir"])

    main([str(run), "--reference", "base"])
    md = (run / "report" / "answers.md").read_text()
    assert md.strip() in capsys.readouterr().out
    rows = json.loads((run / "report" / "answers.json").read_text())["rows"]
    by = {(r["config"], r["level"], r["klass"]): r for r in rows}
    base, other = by[("base", "C=2", "all")], by[("other", "C=2", "all")]
    assert base["is_reference"] and not other["is_reference"]
    assert other["n"] > 0 and other["valid_pct"] == 100 and other["canary_n"] >= 2
    assert other["canary_pct"] == 100  # greedy canary never changes
    assert ("other", "C=2", "chat") in by
    assert "| other | C=2 | all | 100.0 |" in md

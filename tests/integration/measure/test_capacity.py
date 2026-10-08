"""Closed-loop capacity: slower fake engine → smaller C_max; recording and resume work like `make run`."""

import json
import sys
from pathlib import Path

import yaml

from cli.capacity import run_capacity

FAKE_ENGINE = str(Path(__file__).parents[2] / "fakes" / "fake_engine.py")


def experiment(tmp_path, name: str, slowdown_at: str) -> Path:
    spec = tmp_path / "spec.yaml"
    spec.write_text(
        "name: s\nclasses:\n  chat: {share: 1.0, first_tok: 20, out_tok: 8}\nturns: 1\n"
        "think: {median_s: 103, p90_s: 1032}\n"  # must be overridden to 0 by cli.capacity
    )
    exp = {
        "name": name,
        "model_path": "-",
        "engine": {
            "kind": "custom",
            "health": "/health",
            "command": [
                sys.executable,
                FAKE_ENGINE,
                "--port",
                "{port}",
                "--decode-s",
                "0.005",
                "--slowdown-at",
                slowdown_at,
            ],
        },
        "workload": str(spec),
        "prompts": "words",
        "slo_tiers": {"standard": {"ttft_s": 1.0, "tpot_s": 0.020}},
        "pass_ratio": 0.9,
        "search": {"start": 2, "max_users": 64, "warmup_s": 0.3, "measure_s": 1.0, "rel_tol": 0},
        "results_dir": str(tmp_path / "results"),
    }
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(exp))
    return path


def test_slow_engine_has_smaller_c_and_report_is_written(tmp_path):
    fast = run_capacity(experiment(tmp_path, "fast", "4"), argv=["cli.capacity", "fast.yaml"])
    slow = run_capacity(experiment(tmp_path, "slow", "1"), argv=["cli.capacity", "slow.yaml"])
    f, s = fast["rows"][0], slow["rows"][0]
    assert 0 < s.c_max < f.c_max
    assert f.r_mean_s > 0 and f.users_mean_z > f.users_median_z > f.c_max  # Z = 0 would give U = C
    report = json.loads((Path(fast["run_dir"]) / "capacity.json").read_text())
    assert report["tiers"][0]["c_max"] == f.c_max
    for name in ("command.txt", "metadata.json", "summary.parquet"):
        assert (Path(fast["run_dir"]) / name).exists()


def test_rerun_into_same_run_dir_reuses_levels(tmp_path):
    exp = experiment(tmp_path, "again", "4")
    first = run_capacity(exp, argv=["x"])
    again = run_capacity(exp, argv=["x"], run_dir=Path(first["run_dir"]))
    assert again["rows"] == first["rows"]

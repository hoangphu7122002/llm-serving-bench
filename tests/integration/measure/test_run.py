"""End to end: an experiment YAML → engine process → capacity search → recorded, resumable results."""

import json
import sys
from pathlib import Path

import polars as pl
import yaml

from cli.run import run_experiment

FAKE_ENGINE = str(Path(__file__).parents[2] / "fakes" / "fake_engine.py")


def experiment(tmp_path) -> Path:
    spec = tmp_path / "spec.yaml"
    spec.write_text(
        "name: s\nclasses:\n  chat: {share: 1.0, first_tok: 20, out_tok: 8}\nturns: 1\nthink: {fixed_s: 0}\n"
    )
    exp = {
        "name": "e2e",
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
                "4",
            ],
        },
        "workload": str(spec),
        "prompts": "words",
        "slo_tiers": {"standard": {"ttft_s": 1.0, "tpot_s": 0.020}},  # capacity ≈ 12 users (see fake_engine)
        "pass_ratio": 0.9,
        "search": {"start": 2, "max_users": 64, "warmup_s": 0.3, "measure_s": 1.0, "rel_tol": 0},
        "results_dir": str(tmp_path / "results"),
    }
    path = tmp_path / "e2e.yaml"
    path.write_text(yaml.safe_dump(exp))
    return path


def test_experiment_finds_the_fake_engines_capacity_and_records_everything(tmp_path):
    out = run_experiment(experiment(tmp_path), argv=["cli.run", "e2e.yaml"])
    assert 6 <= out["users"]["standard"] <= 16
    run = Path(out["run_dir"])
    for f in (
        "command.txt",
        "engine_cmd.txt",
        "config.resolved.yaml",
        "metadata.json",
        "env.txt",
        "server.log",
        "summary.parquet",
    ):
        assert (run / f).exists(), f
    assert json.loads((run / "metadata.json").read_text())["status"] == "ok"
    levels = pl.read_parquet(run / "summary.parquet")
    assert set(levels["users"]) == {
        int(p.stem.split("=")[1]) for p in (run / "levels").glob("U=*.parquet") if "." not in p.stem
    }
    index = pl.read_csv(tmp_path / "results" / "runs.csv")
    assert index["users_standard"].to_list() == [out["users"]["standard"]]


def test_rerunning_into_the_same_run_dir_reuses_measured_levels(tmp_path):
    exp = experiment(tmp_path)
    first = run_experiment(exp, argv=["x"])
    again = run_experiment(exp, argv=["x"], run_dir=Path(first["run_dir"]))
    assert again["measured_now"] == [] and again["users"] == first["users"]

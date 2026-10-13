"""End to end: cli.best_case against the fake engine process: resumable levels, report, bad spec."""

import json
import sys
from pathlib import Path

import yaml

from cli.best_case import main

FAKE_ENGINE = str(Path(__file__).parents[2] / "fakes" / "fake_engine.py")


def experiment(tmp_path) -> Path:
    exp = {
        "name": "bc",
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
                "0.002",
                "--prefill-s",
                "0.01",
            ],
        },
        "prompts": "words",
        "results_dir": str(tmp_path / "results"),
    }
    path = tmp_path / "exp.yaml"
    path.write_text(yaml.safe_dump(exp))
    return path


SPEC = json.dumps(
    {
        "concurrency": [1, 4, 16],
        "prompt_tokens": [20, 40],
        "max_tokens": 16,
        "engines": [{"name": "fake-a", "engine": "x"}, {"name": "fake-b", "engine": "x"}],
    }
)


def run(tmp_path, *extra):
    main(
        [
            "--experiment",
            str(experiment(tmp_path)),
            "--spec",
            SPEC,
            "--out",
            str(tmp_path / "out"),
            "--no-engine-preset",
            "--quick",
            *extra,
        ]
    )


def test_sweep_writes_levels_and_a_report_for_every_engine_entry(tmp_path):
    try:
        run(tmp_path)
    except SystemExit as e:
        assert e.code == 0
    out = tmp_path / "out"
    for name in ("fake-a", "fake-b"):
        assert sorted(p.name for p in (out / name / "levels").glob("C=*.json")) == [
            "C=1.json",
            "C=4.json",
        ]  # quick: C <= 4
        row = json.loads((out / name / "levels" / "C=4.json").read_text())
        assert row["failed"] == 0 and row["short"] == 0 and row["ok"] > 0 and row["agg_tps"] > 0
        assert (out / name / "levels" / "C=4.parquet").exists() and (out / name / "metadata.json").exists()
    c1 = json.loads((out / "fake-a" / "levels" / "C=1.json").read_text())["agg_tps"]
    c4 = json.loads((out / "fake-a" / "levels" / "C=4.json").read_text())["agg_tps"]
    assert c4 > c1  # the fake engine batches too
    md = (out / "report.md").read_text()
    assert "## fake-a" in md and "## fake-b" in md and "~75 tok/s" in md
    assert len(json.loads((out / "best-case.json").read_text())["results"]) == 2


def test_rerun_reuses_finished_levels(tmp_path):
    for _ in range(2):
        try:
            run(tmp_path, "--engine-name", "fake-a")
        except SystemExit as e:
            assert e.code == 0
    mtime = (tmp_path / "out" / "fake-a" / "levels" / "C=1.json").stat().st_mtime
    try:
        run(tmp_path, "--engine-name", "fake-a")
    except SystemExit:
        pass
    assert (tmp_path / "out" / "fake-a" / "levels" / "C=1.json").stat().st_mtime == mtime


def test_a_bad_spec_exits_2(tmp_path):
    try:
        main(
            [
                "--experiment",
                str(experiment(tmp_path)),
                "--spec",
                '{"engines": []}',
                "--out",
                str(tmp_path / "o"),
            ]
        )
    except SystemExit as e:
        assert e.code == 2
    else:
        raise AssertionError("expected exit 2")

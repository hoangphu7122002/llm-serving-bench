"""Fixed-concurrency probe: several engine variants × concurrency levels → one comparable table."""

import json
import sys
from pathlib import Path

import polars as pl
import yaml

from cli.probe import run_probe

FAKE_ENGINE = str(Path(__file__).parents[2] / "fakes" / "fake_engine.py")


def probe_yaml(tmp_path) -> Path:
    spec = tmp_path / "spec.yaml"
    spec.write_text(
        "name: s\nclasses:\n  chat: {share: 1.0, first_tok: 20, out_tok: 12}\n"
        "turns: 1\nthink: {fixed_s: 30}\n"
    )
    exp = {
        "name": "probe-e2e",
        "model_path": "-",
        "engine": {
            "kind": "custom",
            "health": "/health",
            "command": [sys.executable, FAKE_ENGINE, "--port", "{port}", "--slowdown-at", "4"],
        },
        "workload": str(spec),  # its think time is ignored: a probe keeps exactly C requests in flight
        "prompts": "words",
        "probe": {"concurrency": [1, 8], "warmup_s": 0.2, "measure_s": 0.8, "start_spread_s": 0.05},
        "variants": {"fast": {"decode-s": "0.002"}, "slow": {"decode-s": "0.008"}},
        "results_dir": str(tmp_path / "results"),
    }
    path = tmp_path / "probe.yaml"
    path.write_text(yaml.safe_dump(exp))
    return path


def test_probe_measures_every_variant_at_every_concurrency(tmp_path):
    out = run_probe(probe_yaml(tmp_path), argv=["x"])
    df = pl.read_parquet(Path(out["run_dir"]) / "probe.parquet")
    assert sorted(zip(df["variant"], df["concurrency"], strict=True)) == [
        ("fast", 1),
        ("fast", 8),
        ("slow", 1),
        ("slow", 8),
    ]
    tpot = {(v, c): t for v, c, t in zip(df["variant"], df["concurrency"], df["tpot_p50_ms"], strict=True)}
    assert tpot[("fast", 1)] < tpot[("slow", 1)]  # the variant flag reached the engine
    assert tpot[("fast", 8)] > tpot[("fast", 1)]  # decode slows with requests in flight
    assert (Path(out["run_dir"]) / "command.txt").exists() and (
        Path(out["run_dir"]) / "fast.server.log"
    ).exists()


def test_probe_resumes_without_remeasuring(tmp_path):
    exp = probe_yaml(tmp_path)
    first = run_probe(exp, argv=["x"])
    again = run_probe(exp, argv=["x"], run_dir=Path(first["run_dir"]))
    assert again["measured_now"] == []


def test_a_variant_that_cannot_start_is_recorded_and_the_probe_goes_on(tmp_path):
    exp_path = probe_yaml(tmp_path)
    exp = yaml.safe_load(exp_path.read_text())
    # "broken" never becomes ready (like an engine that OOMs at start-up) → EngineError after the timeout
    exp["variants"] = {"broken": {"delay": "60"}, "fast": {"decode-s": "0.002"}}
    exp["probe"]["ready_timeout_s"] = 3
    exp_path.write_text(yaml.safe_dump(exp))
    out = run_probe(exp_path, argv=["x"])
    df = pl.read_parquet(Path(out["run_dir"]) / "probe.parquet")
    broken = df.filter(pl.col("variant") == "broken")
    assert broken["status"].to_list() == ["failed", "failed"] and broken["error"][0]
    assert df.filter(pl.col("variant") == "fast")["status"].to_list() == ["ok", "ok"]
    assert {"att_strict", "att_standard", "att_relaxed"} <= set(df.columns)


def test_probe_saves_answers_canary_and_uses_a_variant_model(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "models"))
    exp_path = probe_yaml(tmp_path)
    exp = yaml.safe_load(exp_path.read_text())
    exp["engine"]["command"].append("{model_path}")  # the fake engine ignores it; engine_cmd shows it
    exp["probe"]["concurrency"] = [2]
    exp["canary"] = {"every_s": 0.1, "max_tokens": 8}
    exp["variants"] = {"base": {"decode-s": "0.002"}, "fp8": {"_model": "qwen3-4b-fp8", "decode-s": "0.002"}}
    exp_path.write_text(yaml.safe_dump(exp))
    run = Path(run_probe(exp_path, argv=["x"])["run_dir"])

    df = pl.read_parquet(run / "probe.parquet")
    cmd = dict(zip(df["variant"], df["engine_cmd"], strict=True))
    assert "models/qwen3-4b-instruct-2507-fp8 " in cmd["fp8"] and " - " in cmd["base"]  # _model → weights
    answers = pl.read_parquet(run / "levels" / "fp8_C=2.answers.parquet")
    assert answers.height > 0 and answers["answer"].str.len_chars().min() > 0
    assert answers["prompt_sha"].str.len_chars().min() == 16
    timings = pl.read_parquet(run / "levels" / "fp8_C=2.parquet")
    assert "answer" not in timings.columns
    # answers: every request of the level (warm-up included); the window's ones are the timing rows
    assert answers.filter(pl.col("in_window")).height == timings.height <= answers.height
    canary = (run / "levels" / "base_C=2.canary.jsonl").read_text().splitlines()
    assert len(canary) >= 2 and len({json.loads(c)["answer"] for c in canary}) == 1  # greedy: never changes


def test_variant_concurrency_and_sampling_override_and_the_deadline_skips(tmp_path):
    import time

    exp_path = probe_yaml(tmp_path)
    exp = yaml.safe_load(exp_path.read_text())
    exp["sampling"] = {"temperature": 0}
    exp["variants"] = {
        "fast": {"decode-s": "0.002"},
        "t07": {"decode-s": "0.002", "_sampling": {"temperature": 0.7}, "_concurrency": [2]},
    }
    exp_path.write_text(yaml.safe_dump(exp))
    out = run_probe(exp_path, argv=["x"])
    df = pl.read_parquet(Path(out["run_dir"]) / "probe.parquet")
    assert sorted(zip(df["variant"], df["concurrency"], strict=True)) == [
        ("fast", 1),
        ("fast", 8),
        ("t07", 2),
    ]
    assert "--_sampling" not in df["engine_cmd"][0] + df["engine_cmd"][2]  # popped, never an engine flag
    # nothing fits before the deadline: no variant starts, no row is written (a resume measures them)
    import pytest

    with pytest.raises(SystemExit, match="no level measured"):
        run_probe(exp_path, argv=["x"], run_dir=tmp_path / "late", deadline=time.time() + 60, variant_min=5)
    assert not (tmp_path / "late" / "probe.parquet").exists()

"""Fixed-concurrency probe: several engine variants × concurrency levels → one comparable table."""

import json
import sys
from pathlib import Path

import polars as pl
import yaml

from cli.probe import run_embed_probe, run_probe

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


def test_embedding_probe_ladders_single_and_batch_calls_and_derives_the_capacity(tmp_path):
    exp_path = probe_yaml(tmp_path)
    exp = yaml.safe_load(exp_path.read_text())
    exp["probe"] = {"concurrency": [1, 4], "warmup_s": 0.2, "measure_s": 0.8, "start_spread_s": 0.05}
    exp["embed"] = {
        "limit_p95_ms": 100,
        "requests": {
            "single": {"inputs": 1, "tokens": 16},
            "batch": {"inputs": 4, "tokens": 16, "concurrency": [2]},
        },
    }
    exp["variants"] = {"fast": {"prefill-s": "0.005"}}
    exp_path.write_text(yaml.safe_dump(exp))
    out = run_embed_probe(exp_path, argv=["x"])
    run = Path(out["run_dir"])
    df = pl.read_parquet(run / "embed.parquet")
    assert sorted(zip(df["request"], df["concurrency"], strict=True)) == [
        ("batch", 2),
        ("single", 1),
        ("single", 4),
    ]
    assert (df["n_failed"] == 0).all() and (df["n"] > 0).all()  # the fake answers one vector per input
    rate = {(r, c): x for r, c, x in zip(df["request"], df["concurrency"], df["calls_per_s"], strict=True)}
    assert rate[("single", 4)] > 2 * rate[("single", 1)]  # 4 clients in flight, served in parallel
    batch = df.filter(pl.col("request") == "batch").row(0, named=True)
    assert abs(batch["inputs_per_s"] - 4 * batch["calls_per_s"]) < 0.1
    cap = {c["request"]: c for c in json.loads((run / "embed-capacity.json").read_text())}
    assert cap["single"]["at_slo"]["concurrency"] == 4 and cap["batch"]["saturation"]["concurrency"] == 2
    assert len(json.loads((run / "probe.json").read_text())) == 3
    assert (run / "levels" / "fast_single_C=4.parquet").exists() and (run / "fast.server.log").exists()
    assert run_embed_probe(exp_path, argv=["x"], run_dir=run)["measured_now"] == []  # resumable

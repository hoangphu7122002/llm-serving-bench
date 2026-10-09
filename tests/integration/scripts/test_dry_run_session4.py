"""Dry run of GPU session 4 on the fake engine: preflight → quality pack + gate → probe → winner → capacity →
validation → three cache runs → report. Tiny windows: each chain takes ~30–40 s."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import polars as pl
import yaml
from script_loader import load_script

ROOT = Path(__file__).parents[3]
s4 = load_script("session4_steps")


def run_session(tmp_path: Path, edit=None, **extra: str) -> tuple[subprocess.CompletedProcess, Path]:
    env = s4.write_dry_configs(tmp_path / "cfg")
    if edit:
        edit(env)
    session = tmp_path / "session"
    p = subprocess.run(
        ["bash", str(ROOT / "scripts" / "session4" / "run_all.sh")],
        env={
            **os.environ,
            **env,
            "DRY": "1",
            "SESSION_DIR": str(session),
            "SESSION_LOG": str(tmp_path / "s.log"),
            "PYTHON_CMD": sys.executable,
            **extra,
        },
        capture_output=True,
        text=True,
        timeout=300,
    )
    return p, session


def steps(session: Path) -> dict[str, str]:
    lines = (session / "steps.txt").read_text().splitlines()
    return {x.split()[0]: " ".join(x.split()[1:-2]) for x in lines}


def test_the_whole_chain_runs_on_the_fake_engine(tmp_path):
    p, session = run_session(tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    assert (session / "DONE").exists() and not (session / "FAILED").exists()
    assert set(steps(session).values()) == {"ok"}

    pre = json.loads((session / "preflight.json").read_text())
    assert pre["int4_ok"] and pre["hicache_ok"] and pre["generate_ok"] and pre["errors"] == []

    # quality: one raw file per label, scored vs bf16; the spoiled int4 engine fails the gate
    assert sorted(x.stem for x in (session / "quality" / "raw").glob("*.jsonl")) == [
        "bf16",
        "bf16-noise",
        "fp8",
        "int4",
        "int4-kvfp8",
    ]
    assert "| int4 |" in (session / "report" / "quality.md").read_text()
    gate = json.loads((session / "quality_gate.json").read_text())
    assert gate["bf16"]["pass"] and gate["fp8"]["pass"] and gate["int4-kvfp8"]["pass"]
    assert not gate["int4"]["pass"] and gate["int4"]["reasons"]

    # probe: the check variant only at its own level; answers keep warm-up requests (in_window column)
    probe = pl.read_parquet(session / "probe" / "probe.parquet")
    assert probe.filter(pl.col("variant") == "bf16-t07")["concurrency"].to_list() == [4]
    answers = pl.read_parquet(session / "probe" / "levels" / "fp8_C=4.answers.parquet")
    timings = pl.read_parquet(session / "probe" / "levels" / "fp8_C=4.parquet")
    assert answers.filter(pl.col("in_window")).height == timings.height

    # winner: int4 is the fastest with the fewest flags, but its quality failed → int4-kvfp8
    winner = json.loads((session / "probe" / "winner.json").read_text())
    assert winner["variant"] == "int4-kvfp8" and "int4" not in winner["only"]
    assert "bf16-t07" not in winner["only"]
    best = yaml.safe_load((session / "configs" / "capacity-best.yaml").read_text())
    assert best["engine_args"]["kv-cache-dtype"] == "fp8_e4m3" and best["sampling"] == {"temperature": 0}

    cap = json.loads((session / "capacity-best" / "capacity.json").read_text())
    assert cap["tiers"][0]["c_max"] > 0
    assert (session / "validate" / "summary.parquet").exists()
    for run in ("on", "off", "hicache"):
        cfg = yaml.safe_load((session / "configs" / f"cache-{run}.yaml").read_text())
        assert cfg["search"]["fixed"] and cfg["search"]["start"] == 4  # CACHE_MAX_U
        assert list((session / f"cache-{run}" / "levels").glob("U=4.json"))

    report = (session / "report" / "report.md").read_text()
    for section in ("## Preflight", "## Quality pack", "### Gate", "## Winner: `int4-kvfp8`", "## Capacity",
                    "## Validation: U =", "## Prefix cache / HiCache", "| cache-hicache |"):  # fmt: skip
        assert section in report, section
    assert (session / "report" / "answers.md").exists()
    assert "DRY: no push" in p.stdout and not (session / "HF.txt").exists()


def test_failed_int4_preflight_drops_int4_labels_and_variants_and_hicache_run(tmp_path):
    def broken_smoke_engines(env):
        path = Path(env["SESSION_EXP"])
        exp = yaml.safe_load(path.read_text())
        for name in ("int4", "hicache"):  # never ready, like an engine that cannot load INT4 / HiCache
            exp["preflight"]["engines"][name]["delay"] = 60
        path.write_text(yaml.safe_dump(exp))

    p, session = run_session(tmp_path, edit=broken_smoke_engines)
    assert p.returncode == 0, p.stdout + p.stderr
    assert set(steps(session).values()) == {"ok"}
    pre = json.loads((session / "preflight.json").read_text())
    assert not pre["int4_ok"] and not pre["hicache_ok"] and len(pre["errors"]) == 2
    labels = json.loads((session / "quality" / "labels.json").read_text())
    assert labels["int4"]["status"] == labels["int4-kvfp8"]["status"] == "skipped"
    probe = yaml.safe_load((session / "configs" / "probe.yaml").read_text())
    assert not [v for v in probe["variants"] if v.startswith("int4")]
    assert json.loads((session / "probe" / "winner.json").read_text())["variant"] == "fp8"
    assert not (session / "configs" / "cache-hicache.yaml").exists()
    assert (session / "cache-on").exists() and not (session / "cache-hicache").exists()


def test_a_failed_quality_step_leaves_only_bf16_weights_to_win_and_the_session_goes_on(tmp_path):
    p, session = run_session(tmp_path, QUALITY_CORPUS_DIR=str(tmp_path / "missing"))
    assert p.returncode == 0, p.stdout + p.stderr
    assert (session / "DONE").exists()
    st = steps(session)
    assert st["02_quality"].startswith("failed") and not (session / "quality_gate.json").exists()
    labels = json.loads((session / "quality" / "labels.json").read_text())
    assert {v["status"] for v in labels.values()} == {"error"}
    winner = json.loads((session / "probe" / "winner.json").read_text())
    assert winner["only"] == ["bf16"] and winner["variant"] == "bf16"
    assert st["05_capacity"] == st["07_cache"] == st["08_report"] == "ok"


def test_a_probe_without_any_level_falls_back_to_bf16(tmp_path):
    # the probe's own deadline is already past (reserve > time left): no variant starts → no probe.parquet
    p, session = run_session(
        tmp_path, SESSION_DEADLINE=str(int(time.time()) + 3 * 3600), PROBE_RESERVE_MIN="1000"
    )
    assert p.returncode == 0, p.stdout + p.stderr
    st = steps(session)
    assert st["03_probe"].startswith("failed") and st["04_winner"] == "ok"
    winner = json.loads((session / "probe" / "winner.json").read_text())
    assert winner["variant"] == "bf16" and winner["reason"].startswith("fallback")
    assert (session / "capacity-best" / "capacity.json").exists()  # later steps used the fallback


def test_the_deadline_skips_gpu_steps_but_the_report_still_runs(tmp_path):
    p, session = run_session(tmp_path, SESSION_DEADLINE=str(int(time.time()) + 60))
    assert p.returncode == 0, p.stdout + p.stderr
    st = steps(session)
    assert st["01_preflight"] == "skipped (deadline)" and st["07_cache"] == "skipped (deadline)"
    assert st["08_report"] == "ok" and (session / "report" / "report.md").exists()
    assert not (session / ".done" / "05_capacity").exists()  # a resume with more time runs it

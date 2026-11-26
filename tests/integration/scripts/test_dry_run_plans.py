"""Dry runs of both plans on the fake engine, through `bash scripts/ops/run_plan.sh <plan>`.

backends: probe → winner → quality → capacity → validate.
quant-cache: preflight → quality pack + gate → probe → winner → capacity → validate → cache runs → report.
quality-vllm: quality pack of one "vLLM" label (fake engine, api vllm) + reuse of the other labels' raw files.
Ported from the session-3 / session-4 dry-run tests."""

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import polars as pl
import yaml
from script_loader import load_script

ROOT = Path(__file__).parents[3]
qc = load_script("ops/plan_steps")


def steps_status(session: Path) -> dict[str, str]:
    lines = (session / "steps.txt").read_text().splitlines()
    return {x.split()[0]: " ".join(x.split()[1:-2]) for x in lines}


# ---- plan backends --------------------------------------------------------------------------------------
def test_backends_dry_run_produces_probe_winner_and_capacity(tmp_path):
    watch = load_script("vendors/lightning/gpu_session_watch")
    env = watch.write_dry_run_configs(tmp_path / "cfg")
    session = tmp_path / "session"
    p = subprocess.run(
        ["bash", str(ROOT / "scripts" / "ops" / "run_plan.sh"), "backends"],
        env={
            **os.environ,
            **env,
            "DRY": "1",
            "SESSION_DIR": str(session),
            "SESSION_LOG": str(tmp_path / "s.log"),
            "PYTHON_CMD": sys.executable,
        },
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert p.returncode == 0, p.stdout + p.stderr
    assert (session / "DONE").exists() and not (session / "FAILED").exists()
    assert (session / "probe" / "probe.parquet").exists()
    winner = json.loads((session / "probe" / "winner.json").read_text())
    assert winner["variant"] == "fast"  # same score as "slow", lower TPOT
    best = yaml_load(session / "configs" / "capacity-best.yaml")
    assert best["engine_args"]["decode-s"] == "0.002"  # winner → F8 config
    assert (session / "configs" / "best.env").read_text() == "export SESSION3_DRY_MARK=1\n"
    for run in ("capacity-baseline", "capacity-best"):
        cap = json.loads((session / run / "capacity.json").read_text())
        assert cap["tiers"][0]["c_max"] > 0
    assert (tmp_path / "s.log").exists()
    # F7 (fake engine serves logprobs; bf16 vs FP8 engines side by side) and validation also ran
    q = json.loads((session / "quality.json").read_text())
    assert q["within_noise"] and q["kl"]["compared"] > 0 and q["noise"]["mean_kl"] == 0
    assert (session / "best.txt").read_text().strip() == "capacity-best-fp8"
    assert (session / "capacity-best-fp8" / "capacity.json").exists()
    assert (session / "validate" / "summary.parquet").exists()


def test_backends_deadline_skips_fp8_capacity_and_validation(tmp_path):
    watch = load_script("vendors/lightning/gpu_session_watch")
    env = watch.write_dry_run_configs(tmp_path / "cfg")
    session = tmp_path / "session"
    p = subprocess.run(
        ["bash", str(ROOT / "scripts" / "ops" / "run_plan.sh"), "backends"],
        env={
            **os.environ,
            **env,
            "DRY": "1",
            "SESSION_DIR": str(session),
            "SESSION_LOG": str(tmp_path / "s.log"),
            "PYTHON_CMD": sys.executable,
            "SESSION_DEADLINE": str(int(time.time()) + 60),  # 1 min left: neither step fits
        },
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert p.returncode == 0, p.stdout + p.stderr
    assert (session / "DONE").exists()
    assert "capacity-best-fp8 skipped:" in p.stdout and "validation skipped" in p.stdout
    assert (session / "best.txt").read_text().strip() == "capacity-best"
    assert not (session / "capacity-best-fp8").exists() and not (session / "validate").exists()
    assert not (session / ".done" / "validate").exists()  # a resume with more time can still run it


def test_backends_failing_quality_step_does_not_stop_the_session(tmp_path):
    watch = load_script("vendors/lightning/gpu_session_watch")
    env = watch.write_dry_run_configs(tmp_path / "cfg")
    session = tmp_path / "session"
    p = subprocess.run(
        ["bash", str(ROOT / "scripts" / "ops" / "run_plan.sh"), "backends"],
        env={
            **os.environ,
            **env,
            "DRY": "1",
            "SESSION_DIR": str(session),
            "SESSION_LOG": str(tmp_path / "s.log"),
            "PYTHON_CMD": sys.executable,
            "QUALITY_PROMPTS_FILE": str(tmp_path / "missing.txt"),  # forces F7 to fail
        },
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert p.returncode == 0, p.stdout + p.stderr
    assert (session / "DONE").exists()
    q = json.loads((session / "quality.json").read_text())
    assert q["ok"] is False and "FileNotFoundError" in q["error"]
    assert (session / "best.txt").read_text().strip() == "capacity-best"  # FP8 off
    assert not (session / "capacity-best-fp8").exists()
    assert (session / "capacity-best" / "capacity.json").exists() and (session / "validate").exists()


def test_backends_a_failing_step_is_logged_and_the_plan_goes_on(tmp_path):
    session = tmp_path / "session"
    p = subprocess.run(
        ["bash", str(ROOT / "scripts" / "ops" / "run_plan.sh"), "backends"],
        env={
            **os.environ,
            "DRY": "1",
            "SESSION_DIR": str(session),
            "SESSION_LOG": str(tmp_path / "s.log"),
            "PYTHON_CMD": sys.executable,
            "PROBE_EXP": str(tmp_path / "missing.yaml"),
        },
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert p.returncode == 0, p.stdout + p.stderr  # a failed step never ends the plan (contract)
    assert (session / "DONE").exists() and not (session / "FAILED").exists()
    st = steps_status(session)
    assert st["probe"].startswith("failed")
    assert st["winner"].startswith("failed")  # nothing to read: logged, the next step still runs
    assert (session / "PLAN.txt").read_text().strip() == "backends"


def test_backends_a_single_step_runs_alone_and_is_skipped_on_rerun(tmp_path):
    """winner on a fixture probe.parquet: no engine, no earlier steps."""
    import polars as pl

    watch = load_script("vendors/lightning/gpu_session_watch")
    env = watch.write_dry_run_configs(tmp_path / "cfg")
    session = tmp_path / "session"
    (session / "probe").mkdir(parents=True)
    row = {"concurrency": 4, "ttft_p90_ms": 100.0, "tpot_p90_ms": 20.0, "engine_cmd": "x --port 1"}
    pl.DataFrame(
        [
            {**row, "variant": "slow", "tpot_p90_ms": 40.0},
            {**row, "variant": "fast", "tpot_p90_ms": 10.0},
        ]
    ).write_parquet(session / "probe" / "probe.parquet")
    step = ["bash", str(ROOT / "scripts" / "ops" / "steps" / "winner.sh")]
    run_env = {
        **os.environ,
        **env,
        "PLAN": "backends",
        "SESSION_DIR": str(session),
        "PYTHON_CMD": sys.executable,
    }
    p = subprocess.run(step, env=run_env, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stdout + p.stderr
    assert json.loads((session / "probe" / "winner.json").read_text())["variant"] == "fast"
    for f in ("capacity-best.yaml", "capacity-best-fp8.yaml", "f7.json", "best.env"):
        assert (session / "configs" / f).exists()
    (session / "probe" / "winner.json").unlink()
    again = subprocess.run(step, env=run_env, capture_output=True, text=True, timeout=120)
    assert again.returncode == 0 and "skip winner" in again.stdout
    assert not (session / "probe" / "winner.json").exists()  # resume: finished step is not redone


def yaml_load(path):
    import yaml

    return yaml.safe_load(path.read_text())


# ---- plan quant-cache -----------------------------------------------------------------------------------
def run_quant_cache(tmp_path: Path, edit=None, **extra: str) -> tuple[subprocess.CompletedProcess, Path]:
    env = qc.write_dry_configs(tmp_path / "cfg")
    if edit:
        edit(env)
    session = tmp_path / "session"
    p = subprocess.run(
        ["bash", str(ROOT / "scripts" / "ops" / "run_plan.sh"), "quant-cache"],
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


def test_quant_cache_the_whole_chain_runs_on_the_fake_engine(tmp_path):
    p, session = run_quant_cache(tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    assert (session / "DONE").exists() and not (session / "FAILED").exists()
    assert set(steps_status(session).values()) == {"ok"}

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
    assert (session / "PLAN.txt").read_text().strip() == "quant-cache"


def test_quant_cache_failed_int4_preflight_drops_int4_labels_and_variants_and_hicache_run(tmp_path):
    def broken_smoke_engines(env):
        path = Path(env["SESSION_EXP"])
        exp = yaml.safe_load(path.read_text())
        for name in ("int4", "hicache"):  # never ready, like an engine that cannot load INT4 / HiCache
            exp["preflight"]["engines"][name]["delay"] = 60
        path.write_text(yaml.safe_dump(exp))

    p, session = run_quant_cache(tmp_path, edit=broken_smoke_engines)
    assert p.returncode == 0, p.stdout + p.stderr
    assert set(steps_status(session).values()) == {"ok"}
    pre = json.loads((session / "preflight.json").read_text())
    assert not pre["int4_ok"] and not pre["hicache_ok"] and len(pre["errors"]) == 2
    labels = json.loads((session / "quality" / "labels.json").read_text())
    assert labels["int4"]["status"] == labels["int4-kvfp8"]["status"] == "skipped"
    probe = yaml.safe_load((session / "configs" / "probe.yaml").read_text())
    assert not [v for v in probe["variants"] if v.startswith("int4")]
    assert json.loads((session / "probe" / "winner.json").read_text())["variant"] == "fp8"
    assert not (session / "configs" / "cache-hicache.yaml").exists()
    assert (session / "cache-on").exists() and not (session / "cache-hicache").exists()


def test_quant_cache_a_failed_quality_step_leaves_only_bf16_weights_to_win_and_the_session_goes_on(tmp_path):
    p, session = run_quant_cache(tmp_path, QUALITY_CORPUS_DIR=str(tmp_path / "missing"))
    assert p.returncode == 0, p.stdout + p.stderr
    assert (session / "DONE").exists()
    st = steps_status(session)
    assert st["quality"].startswith("failed") and not (session / "quality_gate.json").exists()
    labels = json.loads((session / "quality" / "labels.json").read_text())
    assert {v["status"] for v in labels.values()} == {"error"}
    winner = json.loads((session / "probe" / "winner.json").read_text())
    assert winner["only"] == ["bf16"] and winner["variant"] == "bf16"
    assert st["capacity"] == st["cache"] == st["report"] == "ok"


def test_quant_cache_a_probe_without_any_level_falls_back_to_bf16(tmp_path):
    # the probe's own deadline is already past (reserve > time left): no variant starts → no probe.parquet
    p, session = run_quant_cache(
        tmp_path, SESSION_DEADLINE=str(int(time.time()) + 3 * 3600), PROBE_RESERVE_MIN="1000"
    )
    assert p.returncode == 0, p.stdout + p.stderr
    st = steps_status(session)
    assert st["probe"].startswith("failed") and st["winner"] == "ok"
    winner = json.loads((session / "probe" / "winner.json").read_text())
    assert winner["variant"] == "bf16" and winner["reason"].startswith("fallback")
    assert (session / "capacity-best" / "capacity.json").exists()  # later steps used the fallback


def test_quant_cache_the_deadline_skips_gpu_steps_but_the_report_still_runs(tmp_path):
    p, session = run_quant_cache(tmp_path, SESSION_DEADLINE=str(int(time.time()) + 60))
    assert p.returncode == 0, p.stdout + p.stderr
    st = steps_status(session)
    assert st["preflight"] == "skipped (deadline)" and st["cache"] == "skipped (deadline)"
    assert st["report"] == "ok" and (session / "report" / "report.md").exists()
    assert not (session / ".done" / "capacity").exists()  # a resume with more time runs it


def test_default_session_dir_is_runs_id_session_n_plan():
    import shutil

    run = ROOT / "results" / "runs" / "t-default_session7_backends"
    try:
        p = subprocess.run(
            [
                "bash",
                "-c",
                'source scripts/ops/steps/_lib.sh && echo "$SESSION_DIR $(cat "$SESSION_DIR/PLAN.txt")"',
            ],
            cwd=ROOT,
            env={
                **os.environ,
                "PLAN": "backends",
                "SESSION_ID": "t-default",
                "SESSION_NO": "7",
                "PYTHON_CMD": sys.executable,
            },  # fmt: skip
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert p.stdout.split() == ["results/runs/t-default_session7_backends", "backends"], (
            p.stdout + p.stderr
        )
    finally:
        shutil.rmtree(run, ignore_errors=True)


# ---- plan quality-vllm ----------------------------------------------------------------------------------
def run_quality_vllm(
    tmp_path: Path, name: str = "session", **extra: str
) -> tuple[subprocess.CompletedProcess, Path]:
    env = qc.write_dry_configs(tmp_path / f"cfg-{name}")
    session = tmp_path / name
    p = subprocess.run(
        ["bash", str(ROOT / "scripts" / "ops" / "run_plan.sh"), "quality-vllm"],
        env={
            **os.environ,
            **env,
            "DRY": "1",
            "SESSION_DIR": str(session),
            "SESSION_LOG": str(tmp_path / f"{name}.log"),
            "PYTHON_CMD": sys.executable,
            **extra,
        },
        capture_output=True,
        text=True,
        timeout=300,
    )
    return p, session


def test_quality_vllm_dry_run_measures_every_label_scores_and_gates(tmp_path):
    p, session = run_quality_vllm(tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    assert (session / "DONE").exists() and set(steps_status(session).values()) == {"ok"}
    raw = session / "quality" / "raw"
    assert sorted(x.stem for x in raw.glob("*.jsonl")) == ["bf16", "bf16-noise", "fp8", "vllm-fp8"]
    meta = [json.loads(x.read_text().splitlines()[0])["meta"] for x in sorted(raw.glob("*.jsonl"))]
    assert {(m["n"], m["seed"], m["n_tasks"]) for m in meta} == {(3, 0, meta[0]["n_tasks"])}
    assert [m.get("api") for m in meta] == [None, None, None, "vllm"]  # only the vLLM label used its API
    assert "| vllm-fp8 |" in (session / "report" / "quality.md").read_text()
    gate = json.loads((session / "quality_gate.json").read_text())
    assert set(gate) == {"bf16", "bf16-noise", "fp8", "vllm-fp8"} and gate["vllm-fp8"]["pass"]
    assert "## Quality pack" in (session / "report" / "report.md").read_text()
    assert "DRY: no push" in p.stdout


def test_quality_vllm_measures_only_the_vllm_label_and_reuses_the_rest(tmp_path):
    first, earlier = run_quality_vllm(tmp_path, "earlier")
    assert first.returncode == 0, first.stdout + first.stderr
    p, session = run_quality_vllm(tmp_path, "later", REUSE_FROM=str(earlier), QUALITY_MEASURE="vllm-fp8")
    # the earlier run's own vllm-fp8.jsonl is NOT taken: that label is measured now
    assert p.returncode == 0, p.stdout + p.stderr
    raw = session / "quality" / "raw"
    assert sorted(x.stem for x in raw.glob("*.jsonl")) == ["bf16", "bf16-noise", "fp8", "vllm-fp8"]
    for label in ("bf16", "bf16-noise", "fp8"):  # copied byte for byte, not measured again
        assert (raw / f"{label}.jsonl").read_bytes() == (
            earlier / "quality" / "raw" / f"{label}.jsonl"
        ).read_bytes()
    reuse = json.loads((session / "reuse.json").read_text())["quality"]
    assert set(reuse) == {"bf16", "bf16-noise", "fp8"} and all(
        v["from"] == str(earlier) for v in reuse.values()
    )
    assert list(json.loads((session / "quality" / "labels.json").read_text())) == [
        "vllm-fp8"
    ]  # the only engine start
    assert (session / "quality_gate.json").exists()


def test_quality_vllm_stops_before_any_engine_when_a_reused_raw_file_is_missing(tmp_path):
    p, session = run_quality_vllm(tmp_path, REUSE_FROM=str(tmp_path / "nowhere"), QUALITY_MEASURE="vllm-fp8")
    assert p.returncode == 0, p.stdout + p.stderr  # a failed step never ends the plan
    assert steps_status(session)["quality"].startswith("failed")
    assert "bf16: no reused raw file" in p.stdout + p.stderr and "FATAL: reused quality raw files" in p.stdout
    assert not (session / "quality" / "labels.json").exists() and not (session / "quality_gate.json").exists()
    assert not (session / ".done" / "quality").exists()


# ---- plan pd-debug (16b, note 18): the PD debug matrix on fake prefill / decode engines -----------------


def test_pd_debug_matrix_runs_every_variant_and_a_broken_one_does_not_stop_it(tmp_path):
    env = qc.write_dry_configs(tmp_path / "cfg")
    session = tmp_path / "session"
    spec = {
        "replicas": {
            "n": 2,
            "policy": "pd",
            "roles": ["prefill", "decode"],
            "transfer_backend": "mooncake_tcp",
        },
        "engine_args": {"disable-cuda-graph": True},
        "variants": [
            {"name": "fake", "fake_transfer": True},  # SGLang refuses backend fake on a prefill
            {
                "name": "broken",
                "engine_args": {"slowdown-at": "not-a-number"},
            },  # the fake engine exits at start
            {"name": "tcp-base", "env": {"MC_TCP_ENABLE_CONNECTION_POOL": "true"}, "restart_decode": True},
        ],
    }
    p = subprocess.run(
        ["bash", str(ROOT / "scripts" / "ops" / "run_plan.sh"), "pd-debug"],
        env={
            **os.environ,
            **env,
            "DRY": "1",
            "SESSION_DIR": str(session),
            "SESSION_LOG": str(tmp_path / "s.log"),
            "PYTHON_CMD": sys.executable,
            "PD_DEBUG": json.dumps(spec),
        },
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    assert steps_status(session)["pd-debug"] == "ok"
    out = json.loads((session / "pd-debug" / "summary.json").read_text())
    verdicts = {v["name"]: v["verdict"] for v in out["variants"]}
    assert verdicts == {"fake": "OK", "broken": "NO START", "tcp-base": "OK"}
    base = session / "pd-debug" / "tcp-base"
    assert {"replica0-prefill.server.log", "replica1-decode.server.log", "router.server.log"} <= {
        f.name for f in base.iterdir()
    }
    reqs = [json.loads(x) for x in (base / "requests.jsonl").read_text().splitlines()]
    assert {r["phase"] for r in reqs} == {"sequential", "c2", "c4", "rate"} and all(r["ok"] for r in reqs)
    assert "| tcp-base | OK |" in (session / "pd-debug" / "summary.md").read_text()


# ---- plan best-case-l4 (20a, note 21): closed-loop sweep, every engine entry, on the fake engine ---------


def test_best_case_dry_run_measures_every_engine_entry_and_writes_the_report(tmp_path):
    env = qc.write_dry_configs(tmp_path / "cfg")
    session = tmp_path / "session"
    p = subprocess.run(
        ["bash", str(ROOT / "scripts" / "ops" / "run_plan.sh"), "best-case-l4"],
        env={
            **os.environ,
            **env,
            "DRY": "1",
            "SESSION_DIR": str(session),
            "SESSION_LOG": str(tmp_path / "s.log"),
            "PYTHON_CMD": sys.executable,
        },
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    assert steps_status(session)["best-case"] == "ok"
    for name in ("vllm", "sglang"):
        row = json.loads((session / "best-case" / name / "levels" / "C=4.json").read_text())
        assert row["ok"] > 0 and row["failed"] == 0
    md = (session / "best-case" / "report.md").read_text()
    assert "## vllm" in md and "## sglang" in md and "~75 tok/s" in md


# ---- resume after a preemption (BENCH_RESUME=1, set by the Modal session entry) ---------------------------
def _preempted_session(tmp_path: Path) -> Path:
    """A two-l4-length run dir as a preemption leaves it: clock started 10 min ago, validate already ok."""
    session = tmp_path / "session"
    (session / ".done").mkdir(parents=True)
    (session / ".done" / "validate").touch()
    first = {
        "launch_id": "L",
        "first_start": time.time() - 600,
        "hours": 1.0,
        "restarts": 0,
        "restarted_at": [],
    }
    (session / "resume.json").write_text(json.dumps(first))
    (session / "steps.txt").write_text("validate ok 5 s\n")
    return session


def _run_plan(tmp_path: Path, session: Path, **extra: str) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith("BENCH_RESUME")}
    return subprocess.run(
        ["bash", str(ROOT / "scripts" / "ops" / "run_plan.sh"), "two-l4-length"],
        env={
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


def test_a_restart_after_preemption_resumes_keeps_the_cap_and_a_done_run_is_not_rerun(tmp_path):
    session = _preempted_session(tmp_path)
    resume = {"BENCH_RESUME": "1", "BENCH_LAUNCH_ID": "L", "BENCH_HOURS": "1.0"}
    p = _run_plan(tmp_path, session, **resume)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    log = (tmp_path / "s.log").read_text()
    left = re.search(r"RESUMED after preemption \(restart 1\): (\d+) min left of the 1.0 h cap", log)
    assert left and 49 <= int(left.group(1)) <= 50  # the cap counts from the FIRST start, 10 min ago
    assert "skip validate (ok before the restart)" in log and not (session / "validate").exists()
    lines = (session / "steps.txt").read_text().splitlines()
    assert lines[1].startswith("resume restart=1 left_min=") and [x.split()[0] for x in lines[2:]] == [
        "report",
        "push",
    ]
    state = json.loads((session / "resume.json").read_text())
    assert state["restarts"] == 1 and (session / "DONE").exists()
    again = _run_plan(tmp_path, session, **resume)  # restarted once more after the end: nothing runs
    assert again.returncode == 0 and "already DONE" in again.stdout
    assert json.loads((session / "resume.json").read_text()) == state
    assert (session / "steps.txt").read_text().splitlines() == lines


def test_without_the_resume_flag_the_driver_behaves_as_before(tmp_path):
    session = _preempted_session(tmp_path)
    before = (session / "resume.json").read_text()
    p = _run_plan(tmp_path, session)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    assert "RESUMED" not in (tmp_path / "s.log").read_text()
    assert (session / "resume.json").read_text() == before
    st = (session / "steps.txt").read_text().splitlines()
    assert st[1].startswith("validate ok")  # begin() skipped it via .done and the driver logged it, as before
    assert not any(x.startswith("resume") for x in st)


# ---- plans one-l4-embed-capacity-sglang / -vllm (PROBE_MODE embedding, note 29) -----------------------
def test_embed_capacity_plans_dry_run_the_embedding_ladder_and_report_it(tmp_path):
    watch = load_script("vendors/lightning/gpu_session_watch")
    env = watch.write_dry_run_configs(tmp_path / "cfg")
    for plan in ("one-l4-embed-capacity-sglang", "one-l4-embed-capacity-vllm"):
        session = tmp_path / plan
        p = subprocess.run(
            ["bash", str(ROOT / "scripts" / "ops" / "run_plan.sh"), plan],
            env={
                **os.environ,
                **env,
                "DRY": "1",
                "SESSION_DIR": str(session),
                "SESSION_LOG": str(tmp_path / f"{plan}.log"),
                "PYTHON_CMD": sys.executable,
            },
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert p.returncode == 0, p.stdout + p.stderr
        assert (session / "DONE").exists() and not (session / "FAILED").exists()
        rows = json.loads((session / "probe" / "probe.json").read_text())
        ok = [r for r in rows if r["status"] == "ok"]
        assert {r["request"] for r in ok} == {"single", "batch"} and all(r["n_failed"] == 0 for r in ok)
        assert {r["variant"] for r in rows if r["status"] == "failed"} == {"broken"}  # the probe went on
        cap = json.loads((session / "probe" / "embed-capacity.json").read_text())
        assert {(c["variant"], c["request"]) for c in cap} >= {("fast", "single"), ("fast", "batch")}
        report = (session / "report" / "report.md").read_text()
        assert "## Embedding probe" in report and "saturation" in report

"""scripts/vendors/dynamo/launch.sh through measure.adapters.engine (preset dynamo-vllm, kind dynamo), with a
stub python: `-m dynamo.frontend` runs the fake engine on the frontend port, `-m dynamo.vllm` prints its
arguments and sleeps, anything else (the metrics scraper) runs for real. Checks the commands each layout
starts (GPU, ports, connector roles, budgets), readiness by a chat answer, the scraper's file, and that
stopping the engine stops every child (plan dynamo-a100, docs/ops/plans/dynamo-a100.md). No GPU, no Dynamo."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from measure.adapters.engine import Engine
from shared.config import CONFIG_DIR, read_yaml

ROOT = Path(__file__).parents[3]
FAKE = ROOT / "tests" / "fakes" / "fake_engine.py"
STUB = """#!/usr/bin/env bash
if [ "$1" = -m ] && [ "$2" = dynamo.frontend ]; then
  shift 2; port=""
  while [ $# -gt 0 ]; do [ "$1" = --http-port ] && port="$2"; shift; done
  exec {py} {fake} --port "$port"
fi
if [ "$1" = -m ] && [ "$2" = dynamo.vllm ]; then
  echo "WORKER gpu=$CUDA_VISIBLE_DEVICES sys=$DYN_SYSTEM_PORT disc=$DYN_DISCOVERY_BACKEND args: $*"
  exec sleep 600
fi
exec {py} "$@"
"""


@pytest.fixture()
def stub(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)  # the preset's command is a repo-relative path (cli.run runs from the repo root)
    p = tmp_path / "python"
    p.write_text(STUB.format(py=sys.executable, fake=FAKE))
    p.chmod(0o755)
    return str(p)


def start(stub: str, tmp_path: Path, overrides: dict) -> tuple[str, list[str]]:
    preset = read_yaml(CONFIG_DIR / "engines" / "dynamo-vllm.yaml")
    out = tmp_path / "metrics.jsonl"
    log = tmp_path / "server.log"
    eng = Engine(preset, stub, "/models/qwen3-4b-instruct-2507", 0, log,
                 {"metrics-every-s": 0.5, **overrides}, {"DYNAMO_METRICS_OUT": str(out)})  # fmt: skip
    with eng:
        eng.wait_ready(timeout_s=60)
        time.sleep(1.5)  # a few scraper ticks
        pgid = eng.process.pid
    deadline = time.time() + 15
    while time.time() < deadline:  # the whole process group is gone (workers, frontend, scraper)
        if subprocess.run(["pgrep", "-g", str(pgid)], capture_output=True).returncode != 0:
            break
        time.sleep(0.3)
    else:
        pytest.fail("children of the launcher still running after the engine stopped")
    return log.read_text(), out.read_text().splitlines()


def worker_lines(log: str) -> list[str]:
    return [line for line in log.splitlines() if "WORKER gpu=" in line]


def test_agg_starts_two_identical_workers_one_per_gpu_and_a_kv_router(stub, tmp_path):
    log, metrics = start(stub, tmp_path, {"layout": "agg", "router": "kv"})
    w = sorted(worker_lines(log))
    assert len(w) == 2 and "gpu=0" in w[0] and "gpu=1" in w[1]
    for line in w:
        assert "--max-num-batched-tokens 256" in line and "--served-model-name default" in line
        assert "--block-size 64" in line and "kv-events" in line and "disc=file" in line
        assert "--disaggregation-mode" not in line and "kv_connector" not in line
    assert "--router-mode kv" in log and "--discovery-backend file" in log
    srcs = {json.loads(x)["src"] for x in metrics}
    assert {"frontend", "gpu0", "gpu1"} <= srcs  # workers have no /metrics in the stub: recorded as errors
    assert any(json.loads(x)["src"] == "frontend" and "lines" in json.loads(x) for x in metrics)


def test_disagg_puts_decode_on_gpu0_and_prefill_on_gpu1_with_nixl_roles_and_budgets(stub, tmp_path):
    log, _ = start(stub, tmp_path, {"layout": "disagg", "router": "round-robin"})
    w = worker_lines(log)
    decode = next(x for x in w if "--disaggregation-mode decode" in x)
    prefill = next(x for x in w if "--disaggregation-mode prefill" in x)
    assert "gpu=0" in decode and "kv_consumer" in decode and "--max-num-batched-tokens 256" in decode
    assert "gpu=1" in prefill and "kv_producer" in prefill and "--max-num-batched-tokens 2048" in prefill
    assert "NixlConnector" in decode and "kv-events" in prefill
    assert "--router-mode round-robin" in log


def test_a_child_that_exits_stops_the_launcher(stub, tmp_path):
    bad = tmp_path / "python-bad"  # workers die at once: the launcher must exit non-zero, not hang
    bad.write_text(STUB.replace("exec sleep 600", "exit 3").format(py=sys.executable, fake=FAKE))
    bad.chmod(0o755)
    preset = read_yaml(CONFIG_DIR / "engines" / "dynamo-vllm.yaml")
    env = {**os.environ, "DYNAMO_METRICS_OUT": str(tmp_path / "m")}
    proc = subprocess.run(
        ["bash", "scripts/vendors/dynamo/launch.sh", "--python", str(bad), "--port", "18731", "--model", "-"],
        capture_output=True, text=True, timeout=60, env=env,
    )  # fmt: skip
    assert proc.returncode == 1 and "exited (rc=3)" in proc.stdout
    assert preset["kind"] == "dynamo"

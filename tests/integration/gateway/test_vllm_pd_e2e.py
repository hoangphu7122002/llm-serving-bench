"""vLLM PD end to end over real processes (note 19): two fake vLLM engines (kv_producer / kv_consumer) + the
router (pd_protocol vllm / vllm-mooncake), started by ReplicaSet, driven over real sockets; then the PD debug
matrix CLI in dry mode (two variants, the verdict files)."""

import asyncio
import json
import sys
from pathlib import Path

import httpx

from measure.adapters.client import stream_chat
from measure.adapters.replicas import ReplicaSet

FAKE = str(Path(__file__).parents[2] / "fakes" / "fake_engine.py")
PRESET = {"kind": "custom", "health": "/health", "command": [sys.executable, FAKE, "--port", "{port}"]}


def _stream(url: str, n: int):
    async def go():
        async with httpx.AsyncClient(base_url=url, timeout=30) as http:
            msgs = [{"role": "user", "content": "hello there"}]
            return await asyncio.gather(*(stream_chat(http, "default", msgs, 6) for _ in range(n)))

    return asyncio.run(go())


def _run(tmp_path, spec):
    with ReplicaSet(PRESET, sys.executable, "-", tmp_path, spec) as rs:
        rs.wait_ready(30)  # includes the pd smoke request through the router
        out = _stream(rs.base_url, 4)
        metrics = [httpx.get(e.base_url + "/metrics").text for e in rs.engines]
    rows = [json.loads(x) for x in (tmp_path / "requests.router.jsonl").read_text().splitlines()]
    return out, metrics, rows


def test_nixl_push_pd_streams_through_the_router(tmp_path):
    out, metrics, rows = _run(tmp_path, {"n": 2, "policy": "pd", "pd_protocol": "vllm"})
    assert all(r.status == "ok" and len(r.token_times) == 6 for r, _ in out)
    assert len(rows) == 5 and all(r["status"] == 200 and r["kv"] is True for r in rows)  # smoke + 4
    assert (
        "vllm:nixl_bytes_transferred_count" in metrics[0] and " 5" in metrics[0]
    )  # push: the producer writes


def test_mooncake_pd_streams_through_the_router(tmp_path):
    spec = {
        "n": 2,
        "policy": "pd",
        "pd_protocol": "vllm",
        "kv_connector": "MooncakeConnector",
        "bootstrap_port": 18998,
    }
    out, _, rows = _run(tmp_path, spec)
    assert all(r.status == "ok" and len(r.token_times) == 6 for r, _ in out)
    assert len(rows) == 5 and all(r["status"] == 200 and r["prefill_status"] == 200 for r in rows)


def test_the_matrix_cli_dry_writes_one_row_per_variant(tmp_path, monkeypatch):
    from cli import pd_vllm_matrix

    exp = tmp_path / "e.yaml"
    exp.write_text(json.dumps({"name": "x", "model_path": "-", "engine": PRESET}))
    base = {
        "n": 2,
        "policy": "pd",
        "pd_protocol": "vllm",
        "side_channel_port": 15600,
        "bootstrap_port": 15998,
    }
    variants = {
        "push": {},
        "pull": {"kv_connector": "NixlConnector"},
        "mooncake": {"kv_connector": "MooncakeConnector"},
    }
    monkeypatch.delenv("SESSION_DEADLINE", raising=False)
    monkeypatch.setenv("ENGINE_PYTHON", sys.executable)
    pd_vllm_matrix.main(
        [
            "--experiment",
            str(exp),
            "--replicas",
            json.dumps(base),
            "--variants",
            json.dumps(variants),
            "--out",
            str(tmp_path / "m"),
            "--dry",
            "--ready-timeout-s",
            "30",
        ]
    )
    res = json.loads((tmp_path / "m" / "verdict.json").read_text())["variants"]
    assert [(r["name"], r["verdict"]) for r in res] == [
        ("push", "works"),
        ("pull", "works"),
        ("mooncake", "works"),
    ]
    assert res[0]["kv"]["kv_gbps"] and res[1]["kv"]["transfers"] > 0  # pull: the consumer reads
    assert "| push | works |" in (tmp_path / "m" / "verdict.md").read_text()

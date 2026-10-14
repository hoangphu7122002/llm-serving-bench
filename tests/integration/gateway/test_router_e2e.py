"""Replica router end to end: two real fake-engine processes + `python -m cli.route`, started by the
launcher (ReplicaSet), driven by the measurement client over real sockets. Streaming, balance, added
delay, shutdown."""

import asyncio
import json
import statistics
import sys
from pathlib import Path

import httpx

from measure.adapters.client import stream_chat
from measure.adapters.replicas import ReplicaSet
from measure.domain.metrics import tpot, ttft

FAKE = str(Path(__file__).parents[2] / "fakes" / "fake_engine.py")
PRESET = {"kind": "custom", "health": "/health", "command": [sys.executable, FAKE, "--port", "{port}"]}
MSG = [{"role": "user", "content": "hello there"}]


def _stream_many(url: str, n: int, concurrency: int, max_tokens: int = 8, content: str = "hello there"):
    async def go():
        sem = asyncio.Semaphore(concurrency)
        async with httpx.AsyncClient(base_url=url, timeout=None) as http:

            async def one():
                async with sem:
                    msgs = [{"role": "user", "content": content}]
                    return await stream_chat(http, "default", msgs, max_tokens)

            return await asyncio.gather(*(one() for _ in range(n)))

    return asyncio.run(go())


def test_two_replicas_behind_the_router_stream_and_share_the_load(tmp_path):
    with ReplicaSet(PRESET, sys.executable, "-", tmp_path, {"n": 2, "policy": "round_robin"}) as rs:
        rs.wait_ready(30)
        out = _stream_many(rs.base_url, n=10, concurrency=4)
        stats = httpx.get(rs.base_url + "/router/stats").json()
        procs = [e.process for e in rs.engines] + [rs.router.process]
    assert all(r.status == "ok" and len(r.token_times) == 8 for r, _ in out)
    assert stats["served"] == [5, 5] and stats["in_flight"] == [0, 0]
    assert all(p.poll() is not None for p in procs)  # every process stopped
    rows = [json.loads(x) for x in (tmp_path / "requests.router.jsonl").read_text().splitlines()]
    assert len(rows) == 10 and {r["replica"] for r in rows} == {0, 1}
    assert (tmp_path / "replica0.server.log").exists() and (tmp_path / "router.server.log").exists()


def test_length_aware_over_real_processes(tmp_path):
    spec = {"n": 2, "policy": "length_aware", "long_threshold_tokens": 100, "chars_per_token": 4.0}
    with ReplicaSet(PRESET, sys.executable, "-", tmp_path, spec) as rs:
        rs.wait_ready(30)
        _stream_many(rs.base_url, n=3, concurrency=3, content="x" * 400)  # 100 tokens: long
        _stream_many(rs.base_url, n=2, concurrency=2, content="short")
        stats = httpx.get(rs.base_url + "/router/stats").json()
    assert stats["served"] == [3, 2] and stats["long_sent"] == 3


def test_the_router_adds_little_delay(tmp_path):
    """Same fake engine, direct vs through the router: TTFT / TPOT medians differ by a few ms only."""
    with ReplicaSet(PRESET, sys.executable, "-", tmp_path, {"n": 2, "policy": "least_loaded"}) as rs:
        rs.wait_ready(30)
        direct_url = rs.engines[0].base_url
        _stream_many(rs.base_url, n=4, concurrency=2)  # warm both paths
        _stream_many(direct_url, n=4, concurrency=2)
        via = [r for r, _ in _stream_many(rs.base_url, n=40, concurrency=2, max_tokens=16)]
        direct = [r for r, _ in _stream_many(direct_url, n=40, concurrency=1, max_tokens=16)]
    d_ttft = statistics.median(map(ttft, via)) - statistics.median(map(ttft, direct))
    d_tpot = statistics.median(map(tpot, via)) - statistics.median(map(tpot, direct))
    print(f"router delay: TTFT {d_ttft * 1e3:+.2f} ms, TPOT {d_tpot * 1e3:+.3f} ms")
    assert d_ttft < 0.010 and d_tpot < 0.002, (d_ttft, d_tpot)  # SLO scale: TTFT 1 s, TPOT 50 ms


def test_pd_prefill_and_decode_processes_behind_the_router(tmp_path):
    """Policy pd over two real fake-engine processes started with SGLang's role flags: the launcher's smoke
    request passes, every request reaches BOTH sides (a PD fake answers 400 without bootstrap fields), the
    decode side streams the answer, and every process stops."""
    spec = {
        "n": 2,
        "policy": "pd",
        "transfer_backend": "mooncake_tcp",
        "engine_env": {"MC_TCP_ENABLE_CONNECTION_POOL": "true"},
    }
    with ReplicaSet(PRESET, sys.executable, "-", tmp_path, spec) as rs:
        rs.wait_ready(30)  # includes the smoke request through the router
        out = _stream_many(rs.base_url, n=6, concurrency=3)
        stats = httpx.get(rs.base_url + "/router/stats").json()
        direct = httpx.post(
            rs.engines[1].base_url + "/v1/chat/completions", json={"messages": MSG}
        ).status_code
        procs = [e.process for e in rs.engines] + [rs.router.process]
    assert all(r.status == "ok" and len(r.token_times) == 8 for r, _ in out)
    assert (
        stats["served"] == [7, 7] and stats["in_flight"] == [0, 0] and stats["roles"] == ["prefill", "decode"]
    )
    assert direct == 400  # the decode fake really runs in PD mode: alone it cannot serve
    assert all(p.poll() is not None for p in procs)
    rows = [json.loads(x) for x in (tmp_path / "requests.router.jsonl").read_text().splitlines()]
    assert len(rows) == 7 and {(r["prefill"], r["replica"], r["prefill_status"]) for r in rows} == {
        (0, 1, 200)
    }
    assert len({r["room"] for r in rows}) == 7
    assert (tmp_path / "replica0-prefill.server.log").exists() and (
        tmp_path / "replica1-decode.server.log"
    ).exists()


def test_a_prefill_with_the_fake_backend_does_not_start_like_sglang_0_5_20(tmp_path):
    """16b: SGLang 0.5.20 asserts at launch that a prefill cannot use --disaggregation-transfer-backend fake.
    The fake engine does the same, so a dry run catches such a plan (it passed 11 / 11 before)."""
    import subprocess

    p = subprocess.run(
        [sys.executable, FAKE, "--port", "1", "--disaggregation-mode", "prefill",
         "--disaggregation-transfer-backend", "fake"],
        capture_output=True, text=True, timeout=30,
    )  # fmt: skip
    assert p.returncode != 0
    assert "Prefill server does not support 'fake' as the transfer backend" in p.stderr


def test_pd_fake_transfer_runs_both_sides_on_the_fake_kv_path(tmp_path):
    """fake_transfer: both engines start with a real backend (mooncake_tcp) and every request carries SGLang's
    fake bootstrap host, so both sides take the FakeKVSender / FakeKVReceiver path (no KV moves)."""
    spec = {"n": 2, "policy": "pd", "transfer_backend": "mooncake_tcp", "fake_transfer": True}
    with ReplicaSet(PRESET, sys.executable, "-", tmp_path, spec) as rs:
        rs.wait_ready(30)
        out = _stream_many(rs.base_url, n=4, concurrency=2)
    assert all(r.status == "ok" and len(r.token_times) == 8 for r, _ in out)
    prefill = (tmp_path / "replica0-prefill.server.log").read_text()
    decode = (tmp_path / "replica1-decode.server.log").read_text()
    assert prefill.count("FakeKVSender") == 5 and decode.count("FakeKVReceiver") == 5  # smoke + 4

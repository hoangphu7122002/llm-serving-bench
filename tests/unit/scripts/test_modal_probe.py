"""Spike probes (note 34): the fake engine and the client run against each other in-process, no Modal."""

import asyncio
import importlib.util
import json
from pathlib import Path

import httpx

D = Path(__file__).resolve().parents[3] / "scripts" / "ops" / "spike" / "modal_probe"


def load(name):
    spec = importlib.util.spec_from_file_location(name, D / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fake, probe = load("fake_engine"), load("client")


def test_percentile_and_summary():
    assert probe.percentile([], 50) is None
    assert probe.percentile([1, 2, 3, 4, 5], 50) == 3
    assert probe.summarize([1.0, 3.0])["mean"] == 2.0
    assert probe.summarize([]) == {"n": 0}


def test_health_and_whoami():
    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=fake.app), base_url="http://t") as c:
            return (
                (await c.get("/health")).json(),
                (await c.get("/whoami")).json(),
                (await c.get("/x")).status_code,
            )

    health, who, missing = asyncio.run(go())
    assert health == {"ok": True} and who["container"] == fake.CONTAINER and missing == 404


def test_stream_shape_and_client_parse(monkeypatch):
    transport = httpx.ASGITransport(app=fake.app)
    monkeypatch.setattr(
        probe,
        "client",
        lambda timeout_s, limits=0: httpx.AsyncClient(transport=transport, base_url="http://t"),
    )

    async def go():
        async with probe.client(5) as c:
            return await probe.stream_once(c, "http://t", max_tokens=5, ttft_ms=10, tpot_ms=1)

    r = asyncio.run(go())
    assert r["ok"] and r["ended"] == "done" and r["tokens"] == 5 and r["container"] == fake.CONTAINER
    assert r["ttft_s"] >= 0.01


def test_chunk_is_valid_sse_json():
    line = fake.chunk(0, "x").decode()
    assert line.startswith("data: ") and json.loads(line[6:])["choices"][0]["delta"]["content"] == "x"


def test_s7_probe_against_fake_engine(monkeypatch):
    transport = httpx.ASGITransport(app=fake.app)
    monkeypatch.setattr(
        probe,
        "client",
        lambda timeout_s, limits=0: httpx.AsyncClient(transport=transport, base_url="http://t"),
    )
    out = asyncio.run(probe.s7("http://t", [2], 0.3, 40, 6))
    row = out["rows"][0]
    assert row["level"] == 2 and row["ok"] == row["calls"] > 0 and row["failed"] == 0
    assert row["ttft_s"]["n"] == row["ok"] and row["tpot_s"]["n"] == row["ok"]


def test_real_body_is_unique_per_request_and_sized():
    import random

    rng = random.Random(1)
    a, b = probe.real_body(100, 20, rng), probe.real_body(100, 20, rng)
    assert a["messages"][0]["content"] != b["messages"][0]["content"]  # a unique head: no prefix-cache hit
    assert a["max_tokens"] == 20 and a["stream"] is True and len(a["messages"][0]["content"].split()) > 70

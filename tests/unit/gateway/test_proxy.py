"""Replica router HTTP side (src/gateway/adapters.py) on in-process fake engines: streaming passes through,
in-flight accounting, length rule on real request bodies, errors. No sockets, no processes."""

import asyncio
import io
import json
import time

import httpx
from fake_llm import FakeLLM

from gateway.adapters import Proxy
from gateway.domain import Router


class Recorder:
    """A Sink that keeps the status, headers and every written piece with its arrival time."""

    def __init__(self, fail_after: int | None = None):
        self.status, self.headers, self.pieces, self.ended = None, [], [], False
        self.fail_after = fail_after

    async def start(self, status, headers):
        self.status, self.headers = status, headers

    async def write(self, data):
        if self.fail_after is not None and len(self.pieces) >= self.fail_after:
            raise ConnectionResetError("client went away")
        self.pieces.append((time.perf_counter(), data))

    async def end(self):
        self.ended = True

    def body(self) -> bytes:
        return b"".join(d for _, d in self.pieces)


def body(content: str, max_tokens: int = 5) -> bytes:
    return json.dumps(
        {
            "model": "default",
            "messages": [{"role": "user", "content": content}],
            "max_tokens": max_tokens,
            "stream": True,
        }  # fmt: skip
    ).encode()


HEADERS = [("Host", "router"), ("Content-Type", "application/json"), ("Content-Length", "1")]


def make(policy="round_robin", fakes=None, log=None, **kw):
    fakes = fakes or [FakeLLM(prefill_s=0.01, decode_s=0.005), FakeLLM(prefill_s=0.01, decode_s=0.005)]
    router = Router(len(fakes), policy, **kw)
    proxy = Proxy(router, [f"http://r{i}" for i in range(len(fakes))], [f.transport() for f in fakes], log)
    return proxy, fakes


def post(proxy, data: bytes, sink=None, path="/v1/chat/completions"):
    sink = sink or Recorder()
    asyncio.run(proxy.handle("POST", path, HEADERS, data, sink))
    return sink


def test_streaming_passes_through_chunk_by_chunk_as_the_engine_sends_them():
    proxy, fakes = make(fakes=[FakeLLM(prefill_s=0.05, decode_s=0.03), FakeLLM()])
    sink = post(proxy, body("hello", max_tokens=6))
    assert sink.status == 200 and sink.ended and ("x-router-replica", "0") in sink.headers
    events = [x for x in sink.body().split(b"\n\n") if x.startswith(b"data: {")]
    tokens = [json.loads(e[6:])["choices"] for e in events]
    assert [c[0]["delta"]["content"] for c in tokens if c] == [f"t{i} " for i in range(6)]
    assert sink.body().endswith(b"data: [DONE]\n\n")
    times = [t for t, d in sink.pieces if b'"content"' in d]
    assert (
        len(times) == 6 and times[-1] - times[0] >= 5 * 0.03 * 0.8
    )  # tokens arrive spread out, not buffered
    assert fakes[0].requests[0]["messages"][0]["content"] == "hello"  # body forwarded unchanged


def test_the_framing_headers_are_not_forwarded():
    seen = {}

    async def one_piece():
        yield b'{"ok": true}'

    def handler(request: httpx.Request):
        seen.update(request.headers)
        return httpx.Response(200, headers={"content-type": "application/json"}, content=one_piece())

    router = Router(1)
    proxy = Proxy(router, ["http://r0"], [httpx.MockTransport(handler)])
    sink = post(proxy, b'{"x": 1}')
    assert (
        seen["host"] == "r0" and seen["content-length"] == "8" and seen["content-type"] == "application/json"
    )
    assert not any(k.lower() in ("content-length", "transfer-encoding") for k, _ in sink.headers)
    assert json.loads(sink.body()) == {"ok": True}


def test_in_flight_is_counted_while_streaming_and_released_after():
    proxy, _ = make(fakes=[FakeLLM(prefill_s=0.05, decode_s=0.02), FakeLLM(prefill_s=0.05, decode_s=0.02)])
    seen = []

    async def go():
        async def watch():
            await asyncio.sleep(0.04)
            seen.append(list(proxy.router.in_flight))

        await asyncio.gather(
            proxy.handle("POST", "/v1/chat/completions", HEADERS, body("a", 8), Recorder()),
            proxy.handle("POST", "/v1/chat/completions", HEADERS, body("b", 8), Recorder()),
            proxy.handle("POST", "/v1/chat/completions", HEADERS, body("c", 8), Recorder()),
            watch(),
        )

    asyncio.run(go())
    assert seen == [[2, 1]]  # round robin 0, 1, 0 — all three still streaming at 40 ms
    assert proxy.router.in_flight == [0, 0] and proxy.router.served == [2, 1]


def test_least_loaded_avoids_the_busy_replica():
    slow, fast = FakeLLM(prefill_s=0.3, decode_s=0.01), FakeLLM(prefill_s=0.0, decode_s=0.001)
    proxy, _ = make("least_loaded", fakes=[slow, fast])

    async def go():
        first = asyncio.create_task(
            proxy.handle("POST", "/v1/chat/completions", HEADERS, body("long one"), Recorder())
        )
        await asyncio.sleep(0.02)  # replica 0 now has one in flight
        for _ in range(3):
            await proxy.handle("POST", "/v1/chat/completions", HEADERS, body("short"), Recorder())
        await first

    asyncio.run(go())
    assert len(slow.requests) == 1 and len(fast.requests) == 3


def test_length_aware_routes_by_the_prompt_in_the_body():
    proxy, (long_r, short_r) = make("length_aware", long_threshold_tokens=3000, chars_per_token=4.0)
    post(proxy, body("x" * 12_000))
    post(proxy, body("x" * 400))
    post(proxy, body("y" * 20_000))
    assert len(long_r.requests) == 2 and len(short_r.requests) == 1
    assert (
        proxy._info("POST", HEADERS, b"not json").prompt_tokens is None
    )  # unparsable: unknown length = short


def test_an_unreachable_replica_is_a_502_and_releases_its_slot():
    def refuse(request):
        raise httpx.ConnectError("connection refused")

    proxy = Proxy(Router(1), ["http://r0"], [httpx.MockTransport(refuse)])
    sink = post(proxy, body("hi"))
    assert sink.status == 502 and "unreachable" in json.loads(sink.body())["error"]
    assert proxy.router.in_flight == [0]


def test_a_client_that_leaves_mid_stream_releases_the_slot():
    proxy, _ = make()
    try:
        post(proxy, body("hi", max_tokens=20), Recorder(fail_after=2))
    except ConnectionResetError:
        pass
    assert proxy.router.in_flight == [0, 0]


def test_health_and_stats_are_answered_by_the_router_itself():
    proxy, fakes = make()
    for path, key in (("/health", "status"), ("/router/stats", "in_flight")):
        sink = Recorder()
        asyncio.run(proxy.handle("GET", path, [], b"", sink))
        assert sink.status == 200 and key in json.loads(sink.body())
    assert fakes[0].requests == [] and fakes[1].requests == []


def test_the_request_log_has_one_line_per_request():
    log = io.StringIO()
    proxy, _ = make("length_aware", log=log, long_threshold_tokens=10, chars_per_token=1.0)
    post(proxy, body("x" * 50))
    post(proxy, body("x"))
    rows = [json.loads(x) for x in log.getvalue().splitlines()]
    assert [r["replica"] for r in rows] == [0, 1] and [r["tok"] for r in rows] == [50, 1]
    assert all(r["status"] == 200 and r["first_s"] is not None and r["total_s"] >= r["first_s"] for r in rows)
    assert rows[1]["in_flight"] == [0, 0]


def test_upstream_count_must_match_the_router():
    import pytest

    with pytest.raises(ValueError, match="upstreams"):
        Proxy(Router(2), ["http://only-one"])

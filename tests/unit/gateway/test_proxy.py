"""Replica router HTTP side (src/gateway/adapters.py) on in-process fake engines: streaming passes through,
in-flight accounting, length rule on real request bodies, errors, the pd (prefill / decode) flow. No sockets,
no processes."""

import asyncio
import io
import json
import random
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


# ---- policy pd: prefill / decode disaggregation (note 17) ------------------------------------------------


def make_pd(prefill=None, decode=None, log=None):
    prefill = prefill or FakeLLM(prefill_s=0.02, decode_s=0.0)
    decode = decode or FakeLLM(prefill_s=0.03, decode_s=0.005)
    router = Router(2, "pd", roles=["prefill", "decode"])
    proxy = Proxy(
        router,
        ["http://127.0.0.1:30001", "http://127.0.0.1:30002"],
        [prefill.transport(), decode.transport()],
        log,
        bootstrap_ports=[8998, None],
        rng=random.Random(7),
    )
    return proxy, prefill, decode


def test_pd_sends_the_same_body_with_bootstrap_fields_to_prefill_and_decode():
    proxy, prefill, decode = make_pd()
    sink = post(proxy, body("hello", max_tokens=4))
    assert sink.status == 200 and sink.ended
    assert ("x-router-replica", "1") in sink.headers and ("x-router-prefill", "0") in sink.headers
    assert len(prefill.requests) == 1 and prefill.requests == decode.requests  # one room pairs both sides
    sent = decode.requests[0]
    assert sent["bootstrap_host"] == "127.0.0.1" and sent["bootstrap_port"] == 8998
    assert sent["bootstrap_room"] == random.Random(7).getrandbits(63)
    assert sent["messages"][0]["content"] == "hello" and sent["stream"] is True  # the rest unchanged
    events = [x for x in sink.body().split(b"\n\n") if x.startswith(b"data: {")]
    assert sum(1 for e in events if json.loads(e[6:])["choices"]) == 4  # the DECODE stream is the answer
    assert proxy.router.in_flight == [0, 0] and proxy.router.served == [1, 1]


def test_pd_fake_transfer_sends_sglang_fake_bootstrap_host_to_both_sides():
    # SGLang 0.5.20 uses FakeKVSender / FakeKVReceiver for a request whose bootstrap_host is 2.2.2.2
    # (disaggregation/utils.py FAKE_BOOTSTRAP_HOST), whatever the engines' --disaggregation-transfer-backend
    prefill, decode = FakeLLM(prefill_s=0.02, decode_s=0.0), FakeLLM(prefill_s=0.03, decode_s=0.005)
    proxy = Proxy(
        Router(2, "pd", roles=["prefill", "decode"]),
        ["http://127.0.0.1:30001", "http://127.0.0.1:30002"],
        [prefill.transport(), decode.transport()],
        bootstrap_ports=[8998, None],
        rng=random.Random(7),
        fake_transfer=True,
    )
    sink = post(proxy, body("hello", max_tokens=4))
    assert sink.status == 200 and sink.ended
    assert prefill.requests == decode.requests and decode.requests[0]["bootstrap_host"] == "2.2.2.2"
    assert decode.requests[0]["bootstrap_port"] == 8998


def test_pd_rooms_differ_between_requests():
    proxy, prefill, _ = make_pd()
    post(proxy, body("a"))
    post(proxy, body("b"))
    assert prefill.requests[0]["bootstrap_room"] != prefill.requests[1]["bootstrap_room"]


def test_pd_a_failing_prefill_ends_the_request_with_502_before_decode_waits_for_kv():
    proxy, _, decode = make_pd(prefill=FakeLLM(fail_with=503), decode=FakeLLM(prefill_s=2.0))
    t0 = time.perf_counter()
    sink = post(proxy, body("hi"))
    assert sink.status == 502 and "prefill replica 0 answered 503" in json.loads(sink.body())["error"]
    assert time.perf_counter() - t0 < 1.0  # did not wait for the decode side
    assert proxy.router.in_flight == [0, 0]


def test_pd_an_unreachable_decode_is_a_502_and_releases_both_slots():
    def refuse(request):
        raise httpx.ConnectError("connection refused")

    router = Router(2, "pd", roles=["prefill", "decode"])
    slow_prefill = FakeLLM(prefill_s=0.5)
    proxy = Proxy(router, ["http://p", "http://d"], [slow_prefill.transport(), httpx.MockTransport(refuse)],
                  bootstrap_ports=[8998, None])  # fmt: skip
    sink = post(proxy, body("hi"))
    assert sink.status == 502 and "decode replica 1 unreachable" in json.loads(sink.body())["error"]
    assert router.in_flight == [0, 0]


def test_pd_a_client_that_leaves_mid_stream_releases_both_slots():
    proxy, _, _ = make_pd(prefill=FakeLLM(prefill_s=0.0), decode=FakeLLM(prefill_s=0.0, decode_s=0.01))
    try:
        post(proxy, body("hi", max_tokens=20), Recorder(fail_after=2))
    except ConnectionResetError:
        pass
    assert proxy.router.in_flight == [0, 0]


def test_pd_requests_without_a_json_object_go_to_a_decode_replica_unchanged():
    seen = []

    async def one_chunk():
        yield b'{"data": []}'

    def record(request):
        seen.append((request.method, request.url.path, request.content))
        return httpx.Response(200, content=one_chunk())  # streamed, as a real engine's body

    router = Router(2, "pd", roles=["prefill", "decode"])
    proxy = Proxy(
        router, ["http://p", "http://d"], [httpx.MockTransport(record)] * 2, bootstrap_ports=[8998, None]
    )
    sink = Recorder()
    asyncio.run(proxy.handle("GET", "/v1/models", [], b"", sink))
    post(proxy, b"not json")
    assert ("x-router-replica", "1") in sink.headers and seen[1][2] == b"not json"
    assert router.served == [0, 2]


def test_pd_log_has_the_prefill_side_and_its_time():
    log = io.StringIO()
    proxy, _, _ = make_pd(log=log)
    post(proxy, body("hi", max_tokens=3))
    (row,) = [json.loads(x) for x in log.getvalue().splitlines()]
    assert (row["replica"], row["prefill"], row["status"], row["prefill_status"]) == (1, 0, 200, 200)
    assert row["prefill_s"] >= 0.02 * 0.8 and row["first_s"] is not None and row["room"] >= 0


def test_pd_needs_one_bootstrap_port_per_prefill():
    import pytest

    router = Router(2, "pd", roles=["prefill", "decode"])
    for ports in (None, [8998], [None, 8998], [8998, 8999]):
        with pytest.raises(ValueError, match="bootstrap ports"):
            Proxy(router, ["http://p", "http://d"], bootstrap_ports=ports)


def _rows(log):
    return [json.loads(x) for x in log.getvalue().splitlines()]


def test_pd_a_stream_that_fails_after_its_200_is_logged_as_the_real_failure():
    cases = (("error", "KV transfer failed"), ("abort", "abort: kv failed"), ("empty", "empty answer"))
    for how, text in cases:
        log = io.StringIO()
        proxy, _, _ = make_pd(decode=FakeLLM(prefill_s=0.0, abort_with=how), log=log)
        out = post(proxy, body("hi", max_tokens=3))
        (row,) = _rows(log)
        assert out.status == 200 and row["http_status"] == 200  # the 200 already went to the client
        assert row["status"] == 502 and text in row["error"] and row["tokens"] == 0


def test_pd_a_good_answer_logs_status_200_no_error_and_its_token_count():
    log = io.StringIO()
    proxy, _, _ = make_pd(log=log)
    post(proxy, body("hi", max_tokens=3))
    (row,) = _rows(log)
    assert (row["status"], row["error"], row["tokens"]) == (200, None, 3)


def test_pd_a_prefill_that_failed_while_decode_answered_is_logged_as_failed():
    log = io.StringIO()
    proxy, _, _ = make_pd(prefill=FakeLLM(fail_with=500), decode=FakeLLM(prefill_s=0.05), log=log)
    post(proxy, body("hi", max_tokens=3))
    (row,) = _rows(log)
    assert row["status"] == 502 and "prefill replica 0 answered 500" in row["error"]


def test_pd_sticky_prefill_keeps_a_conversation_on_one_prefill_through_the_proxy():
    fakes = [FakeLLM(prefill_s=0.0, decode_s=0.0) for _ in range(4)]
    router = Router(4, "pd", roles=["prefill", "prefill", "decode", "decode"], prefill_sticky=True)
    proxy = Proxy(router, [f"http://r{i}" for i in range(4)], [f.transport() for f in fakes],
                  bootstrap_ports=[8998, 8999, None, None], rng=random.Random(1))  # fmt: skip
    for _ in range(3):
        post(proxy, body("same conversation first message", max_tokens=2))
    assert sorted(len(f.requests) for f in fakes[:2]) == [0, 3]

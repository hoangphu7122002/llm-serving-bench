"""Replica router, vLLM PD flows (src/gateway/vllm_pd_proxy.py via Proxy pd_protocol vllm / vllm-mooncake) on
in-process fake vLLM engines: protocol fields, streaming pass-through, 502s, slot accounting, the log.
No sockets."""

import asyncio
import io
import json
import time

import httpx
import pytest

from cli.route import parse_args, pd_layout
from gateway.adapters import Proxy
from gateway.domain import Router

KV = {
    "do_remote_prefill": True,
    "do_remote_decode": False,
    "remote_engine_id": "eng-p",
    "remote_block_ids": [[3]],
    "remote_host": "127.0.0.1",
    "remote_port": 5600,
    "transfer_mode": "push",
}


class Recorder:
    def __init__(self, fail_after=None):
        self.status, self.headers, self.pieces, self.ended, self.fail_after = None, [], [], False, fail_after

    async def start(self, status, headers):
        self.status, self.headers = status, headers

    async def write(self, data):
        if self.fail_after is not None and len(self.pieces) >= self.fail_after:
            raise ConnectionResetError("client went away")
        self.pieces.append((time.perf_counter(), data))

    async def end(self):
        self.ended = True

    def body(self):
        return b"".join(d for _, d in self.pieces)


class FakeVllm:
    """One vLLM engine of a PD pair: records (path, headers, JSON) of every request."""

    def __init__(self, role, status=200, kv=KV, prefill_s=0.01, decode_s=0.01, tokens=4, fail=None):
        self.role, self.status, self.kv, self.prefill_s, self.decode_s, self.tokens = (
            role,
            status,
            kv,
            prefill_s,
            decode_s,
            tokens,
        )
        self.fail, self.requests, self.queries = fail, [], 0

    def transport(self):
        async def handle(request: httpx.Request):
            if request.url.path == "/query":  # Mooncake bootstrap server of the prefill engine
                self.queries += 1
                return httpx.Response(200, json={"0": {"engine_id": "eng-p", "worker_addr": {}}})
            if self.fail:
                raise self.fail
            body = json.loads(request.content)
            self.requests.append((request.url.path, dict(request.headers), body))
            if self.status != 200:
                return httpx.Response(self.status, content=_chunks(b'{"error": {"message": "engine broke"}}'))
            if self.role == "prefill":
                await asyncio.sleep(self.prefill_s)
                out = {"choices": [{"index": 0, "message": {"content": "t"}}]}
                if self.kv is not None:
                    out["kv_transfer_params"] = self.kv
                return httpx.Response(200, json=out)

            async def stream():
                for i in range(self.tokens):
                    await asyncio.sleep(self.decode_s)
                    yield f'data: {{"choices": [{{"delta": {{"content": "t{i} "}}}}]}}\n\n'.encode()
                yield b"data: [DONE]\n\n"

            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=stream())

        return httpx.MockTransport(handle)


async def _chunks(*parts):
    """A streamed body, as a real engine sends it (the router reads raw chunks)."""
    for x in parts:
        yield x


def chat(content="hello", max_tokens=6, **extra):
    return json.dumps(
        {
            "model": "default",
            "messages": [{"role": "user", "content": content}],
            "max_tokens": max_tokens,
            "stream": True,
            **extra,
        }
    ).encode()


HEADERS = [("Host", "router"), ("Content-Type", "application/json"), ("Content-Length", "1")]


def make(prefill=None, decode=None, protocol="vllm", log=None, transports=None):
    prefill = prefill or FakeVllm("prefill")
    decode = decode or FakeVllm("decode")
    router = Router(2, "pd", roles=["prefill", "decode"])
    proxy = Proxy(
        router,
        ["http://127.0.0.1:30001", "http://127.0.0.1:30002"],
        transports or [prefill.transport(), decode.transport()],
        log,
        bootstrap_ports=[8998, None],
        pd_protocol=protocol,
    )
    return proxy, prefill, decode


def post(proxy, data, sink=None):
    sink = sink or Recorder()
    asyncio.run(proxy.handle("POST", "/v1/chat/completions", HEADERS, data, sink))
    return sink


def events(sink):
    return [json.loads(e[6:]) for e in sink.body().split(b"\n\n") if e.startswith(b"data: {")]


def test_prefill_gets_the_toy_proxy_request_then_decode_the_original_plus_kv_params():
    proxy, prefill, decode = make()
    sink = post(proxy, chat("hello", stream_options={"include_usage": True}))
    assert sink.status == 200 and sink.ended
    assert ("x-router-replica", "1") in sink.headers and ("x-router-prefill", "0") in sink.headers
    (_, p_head, p_body), (_, d_head, d_body) = prefill.requests[0], decode.requests[0]
    assert (p_body["stream"], p_body["max_tokens"], "stream_options" in p_body) == (False, 1, False)
    assert p_body["kv_transfer_params"]["do_remote_decode"] is True
    assert d_body["kv_transfer_params"] == KV and d_body["stream"] is True and d_body["max_tokens"] == 6
    assert d_body["stream_options"] == {"include_usage": True} and d_body["messages"][0]["content"] == "hello"
    assert p_head["x-request-id"] == d_head["x-request-id"]  # one id pairs both sides
    assert [e["choices"][0]["delta"]["content"] for e in events(sink)] == [f"t{i} " for i in range(4)]
    assert sink.body().endswith(b"data: [DONE]\n\n")
    assert proxy.router.in_flight == [0, 0] and proxy.router.served == [1, 1]


def test_decode_stream_passes_through_as_it_arrives_not_buffered():
    proxy, _, _ = make(decode=FakeVllm("decode", decode_s=0.03, tokens=6))
    sink = post(proxy, chat())
    times = [t for t, d in sink.pieces if b'"content"' in d]
    assert len(times) == 6 and times[-1] - times[0] >= 5 * 0.03 * 0.8


def test_a_failing_prefill_is_a_502_and_decode_is_never_asked():
    proxy, _, decode = make(prefill=FakeVllm("prefill", status=500))
    sink = post(proxy, chat())
    err = json.loads(sink.body())["error"]
    assert sink.status == 502 and "prefill replica 0 answered 500" in err and "engine broke" in err
    assert decode.requests == [] and proxy.router.in_flight == [0, 0]


def test_an_unreachable_prefill_or_decode_is_a_502_and_releases_the_slots():
    proxy, _, decode = make(prefill=FakeVllm("prefill", fail=httpx.ConnectError("refused")))
    sink = post(proxy, chat())
    assert sink.status == 502 and "prefill replica 0 unreachable" in json.loads(sink.body())["error"]
    assert decode.requests == [] and proxy.router.in_flight == [0, 0]
    proxy, _, _ = make(decode=FakeVllm("decode", fail=httpx.ConnectError("refused")))
    sink = post(proxy, chat())
    assert sink.status == 502 and "decode replica 1 unreachable" in json.loads(sink.body())["error"]
    assert proxy.router.in_flight == [0, 0]


def test_no_kv_params_from_prefill_sends_decode_the_plain_request_and_logs_it():
    log = io.StringIO()
    proxy, _, decode = make(prefill=FakeVllm("prefill", kv=None), log=log)
    assert post(proxy, chat()).status == 200
    assert "kv_transfer_params" not in decode.requests[0][2]
    (row,) = [json.loads(x) for x in log.getvalue().splitlines()]
    assert row["kv"] is False


def test_the_log_line_has_both_sides_and_their_times():
    log = io.StringIO()
    proxy, _, _ = make(prefill=FakeVllm("prefill", prefill_s=0.05), log=log)
    post(proxy, chat())
    (row,) = [json.loads(x) for x in log.getvalue().splitlines()]
    assert (row["replica"], row["prefill"], row["status"], row["prefill_status"], row["kv"]) == (
        1,
        0,
        200,
        200,
        True,
    )
    assert row["prefill_s"] >= 0.04 and row["first_s"] >= row["prefill_s"] and row["decode_first_s"] > 0
    assert row["total_s"] >= row["first_s"] and row["error"] is None and len(row["rid"]) == 32


def test_a_decode_error_status_passes_through_and_is_logged():
    log = io.StringIO()
    proxy, _, _ = make(decode=FakeVllm("decode", status=400), log=log)
    sink = post(proxy, chat())
    assert sink.status == 400 and b"engine broke" in sink.body()
    assert "decode replica 1 answered 400" in json.loads(log.getvalue())["error"]


def test_a_client_that_leaves_mid_stream_releases_both_slots():
    proxy, _, _ = make(decode=FakeVllm("decode", tokens=20))
    with pytest.raises(ConnectionResetError):
        post(proxy, chat(), Recorder(fail_after=2))
    assert proxy.router.in_flight == [0, 0]


def test_non_json_requests_still_go_to_a_decode_replica_unchanged():
    proxy, prefill, decode = make()
    sink = Recorder()
    seen = []

    def record(request):
        seen.append(request.url.path)
        return httpx.Response(200, content=_chunks(b'{"data": []}'))

    proxy, _, _ = make(transports=[prefill.transport(), httpx.MockTransport(record)])
    asyncio.run(proxy.handle("GET", "/v1/models", [], b"", sink))
    assert sink.status == 200 and seen == ["/v1/models"] and prefill.requests == []


# ---- vllm-mooncake: both sides at once, transfer_id + bootstrap address -------------------------------


def test_mooncake_asks_the_bootstrap_once_and_pairs_both_sides_by_transfer_id():
    proxy, prefill, decode = make(protocol="vllm-mooncake")
    assert post(proxy, chat("a")).status == 200 and post(proxy, chat("b")).status == 200
    assert prefill.queries == 1  # remote_engine_id cached per prefill replica
    (_, _, p_body), (_, _, d_body) = prefill.requests[0], decode.requests[0]
    assert p_body["kv_transfer_params"]["transfer_id"] == d_body["kv_transfer_params"]["transfer_id"]
    assert (p_body["stream"], p_body["max_tokens"]) == (False, 1) and d_body["stream"] is True
    dec = d_body["kv_transfer_params"]
    assert dec["remote_bootstrap_addr"] == "http://127.0.0.1:8998" and dec["remote_engine_id"] == "eng-p"
    assert dec["do_remote_prefill"] is True and proxy.router.in_flight == [0, 0]


def test_mooncake_a_failing_prefill_ends_the_request_before_decode_waits_for_kv():
    proxy, _, _ = make(
        prefill=FakeVllm("prefill", status=503),
        decode=FakeVllm("decode", decode_s=2.0),
        protocol="vllm-mooncake",
    )
    t0 = time.perf_counter()
    sink = post(proxy, chat())
    assert sink.status == 502 and "prefill replica 0 answered 503" in json.loads(sink.body())["error"]
    assert time.perf_counter() - t0 < 1.0 and proxy.router.in_flight == [0, 0]


def test_mooncake_without_a_bootstrap_server_is_a_502():
    def no_bootstrap(request):
        raise httpx.ConnectError("refused")

    proxy, _, decode = make(
        protocol="vllm-mooncake",
        transports=[httpx.MockTransport(no_bootstrap), FakeVllm("decode").transport()],
    )
    sink = post(proxy, chat())
    assert sink.status == 502 and "bootstrap server" in json.loads(sink.body())["error"]
    assert proxy.router.in_flight == [0, 0]


# ---- command line ---------------------------------------------------------------------------------------


def test_route_takes_the_protocol_and_nixl_needs_no_bootstrap_ports():
    a = parse_args(
        [
            "--upstream",
            "http://p",
            "--upstream",
            "http://d",
            "--policy",
            "pd",
            "--roles",
            "prefill,decode",
            "--pd-protocol",
            "vllm",
        ]
    )
    assert a.pd_protocol == "vllm" and pd_layout(a) == (["prefill", "decode"], [None, None])
    a = parse_args(
        [
            "--upstream",
            "x",
            "--upstream",
            "y",
            "--policy",
            "pd",
            "--roles",
            "prefill,decode",
            "--pd-protocol",
            "vllm-mooncake",
            "--bootstrap-ports",
            "8998",
        ]
    )
    assert pd_layout(a) == (["prefill", "decode"], [8998, None])
    with pytest.raises(ValueError, match="pd_protocol"):
        Proxy(Router(2, "pd", roles=["prefill", "decode"]), ["http://p", "http://d"], pd_protocol="trt")

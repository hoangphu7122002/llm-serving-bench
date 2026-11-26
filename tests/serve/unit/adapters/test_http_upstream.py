import asyncio

import httpx
import pytest

from serve.adapters.http_upstream import HttpUpstream
from serve.core.errors import UpstreamError


def upstream(handler):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=True)
    return HttpUpstream({"p": "http://engine"}, {"authorization": "Bearer t"}, client=client)


async def drain(u, pool="p"):
    return [c async for c in u.stream(pool, "/v1/chat/completions", {"model": "m"})]


def test_streams_bytes_and_sends_path_headers_and_body():
    seen = {}

    def handler(request):
        seen["url"], seen["auth"], seen["body"] = (
            str(request.url),
            request.headers["authorization"],
            request.content,
        )
        return httpx.Response(200, content=b"data: x\n\n")

    out = asyncio.run(drain(upstream(handler)))
    assert b"".join(out) == b"data: x\n\n"
    assert seen["url"] == "http://engine/v1/chat/completions" and seen["auth"] == "Bearer t"
    assert b'"model"' in seen["body"]


def test_follows_the_303_modal_sends_after_150_seconds():
    def handler(request):
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(303, headers={"location": "/result"})
        return httpx.Response(200, content=b"done")

    assert b"".join(asyncio.run(drain(upstream(handler)))) == b"done"


def test_error_status_and_transport_errors_become_upstream_error():
    with pytest.raises(UpstreamError) as e:
        asyncio.run(drain(upstream(lambda r: httpx.Response(503, content=b"busy"))))
    assert e.value.status == 503

    def boom(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(UpstreamError):
        asyncio.run(drain(upstream(boom)))


def test_unknown_pool():
    with pytest.raises(UpstreamError):
        asyncio.run(drain(upstream(lambda r: httpx.Response(200)), pool="nope"))

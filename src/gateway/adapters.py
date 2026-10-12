"""HTTP side of the replica router: a small asyncio HTTP/1.1 reverse proxy in front of N engines.

    proxy = Proxy(Router(2, "least_loaded"), ["http://127.0.0.1:30001", "http://127.0.0.1:30002"])
    server = await serve(proxy, "127.0.0.1", 8000)        # python -m cli.route … runs exactly this

- Every request goes to the replica the Router picks; the engine's response bytes are written to the client
  as they arrive (chunked transfer), so SSE token streaming and its timing pass through unchanged.
- In-flight accounting: Router.started() before the upstream call, Router.finished() when the response is
  fully streamed, failed, or the client went away (always, in a finally).
- Own endpoints: GET /health (the router is up; the launcher checks the engines itself) and GET /router/stats.
- An engine that cannot be reached → 502 with a JSON error (the load generator counts it as a failed request).
- Optional request log (JSONL, one line per request): replica, estimated prompt tokens, in-flight at pick,
  status, time to first upstream byte and total time — to check balance and the router's own delay.
Stdlib asyncio for the server, httpx (already in the `bench` group) for the upstream side: no new dependency.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections.abc import Sequence
from http import HTTPStatus
from typing import IO, Protocol

import httpx

from gateway.domain import Router

# hop-by-hop / framing headers: never forwarded (each side frames its own connection)
HOP = {
    "connection",
    "keep-alive",
    "proxy-connection",
    "transfer-encoding",
    "content-length",
    "te",
    "trailer",
    "upgrade",
    "host",
}


class Sink(Protocol):
    """Where a response goes: the client socket (SocketSink) or a test recorder."""

    async def start(self, status: int, headers: list[tuple[str, str]]) -> None: ...
    async def write(self, data: bytes) -> None: ...
    async def end(self) -> None: ...


class Proxy:
    def __init__(
        self,
        router: Router,
        upstreams: Sequence[str],
        transports: Sequence[httpx.AsyncBaseTransport] | None = None,
        log: IO[str] | None = None,
    ):
        if len(upstreams) != router.n:
            raise ValueError(f"{len(upstreams)} upstreams for a router of {router.n} replicas")
        limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
        self.router, self.upstreams, self.log = router, list(upstreams), log
        self.clients = [
            httpx.AsyncClient(
                base_url=u,
                timeout=None,
                limits=limits,
                transport=transports[i] if transports else None,
            )
            for i, u in enumerate(upstreams)
        ]

    async def aclose(self) -> None:
        for c in self.clients:
            await c.aclose()
        if self.log:
            self.log.flush()

    def _info(self, method: str, headers: list[tuple[str, str]], body: bytes):
        if not self.router.needs_body or method != "POST" or not body:
            return self.router.info(None)
        try:
            return self.router.info(json.loads(body))
        except (ValueError, UnicodeDecodeError):
            return self.router.info(None)

    async def handle(self, method: str, target: str, headers: list[tuple[str, str]], body: bytes, out: Sink):
        path = target.split("?", 1)[0]
        if method == "GET" and path == "/health":
            return await _send_json(out, 200, {"status": "ok"})
        if method == "GET" and path == "/router/stats":
            return await _send_json(out, 200, self.router.stats())
        info = self._info(method, headers, body)
        i = self.router.pick(info)
        in_flight = list(self.router.in_flight)
        self.router.started(i)
        t0 = time.perf_counter()
        status, t_first = 0, None
        fwd = [(k, v) for k, v in headers if k.lower() not in HOP]
        try:
            req = self.clients[i].build_request(method, target, headers=fwd, content=body)
            try:
                resp = await self.clients[i].send(req, stream=True)
            except httpx.HTTPError as e:
                status = 502
                return await _send_json(out, 502, {"error": f"replica {i} unreachable: {type(e).__name__}"})
            try:
                status = resp.status_code
                head = [(k, v) for k, v in resp.headers.multi_items() if k.lower() not in HOP]
                await out.start(status, head + [("x-router-replica", str(i))])
                async for chunk in resp.aiter_raw():
                    if t_first is None:
                        t_first = time.perf_counter()
                    await out.write(chunk)
                await out.end()
            finally:
                await resp.aclose()  # client gone mid-stream → the engine sees the disconnect and aborts
        finally:
            self.router.finished(i)
            if self.log:
                self.log.write(
                    json.dumps(
                        {
                            "t": round(t0, 4),
                            "path": path,
                            "replica": i,
                            "tok": info.prompt_tokens,
                            "in_flight": in_flight,
                            "status": status,
                            "first_s": None if t_first is None else round(t_first - t0, 4),
                            "total_s": round(time.perf_counter() - t0, 4),
                        }
                    )
                    + "\n"
                )


async def _send_json(out: Sink, status: int, obj: dict) -> None:
    await out.start(status, [("content-type", "application/json")])
    await out.write(json.dumps(obj).encode())
    await out.end()


class SocketSink:
    """HTTP/1.1 response on an asyncio stream, chunked transfer (bytes go out as soon as they are written)."""

    def __init__(self, writer: asyncio.StreamWriter, keep_alive: bool):
        self.writer, self.keep_alive = writer, keep_alive

    async def start(self, status: int, headers: list[tuple[str, str]]) -> None:
        try:
            reason = HTTPStatus(status).phrase
        except ValueError:
            reason = "Unknown"
        lines = [f"HTTP/1.1 {status} {reason}", *(f"{k}: {v}" for k, v in headers)]
        lines += ["transfer-encoding: chunked", f"connection: {'keep-alive' if self.keep_alive else 'close'}"]
        self.writer.write(("\r\n".join(lines) + "\r\n\r\n").encode("latin-1"))

    async def write(self, data: bytes) -> None:
        if data:
            self.writer.write(b"%x\r\n%s\r\n" % (len(data), data))
            await self.writer.drain()

    async def end(self) -> None:
        self.writer.write(b"0\r\n\r\n")
        await self.writer.drain()


async def _read_chunked(reader: asyncio.StreamReader) -> bytes:
    parts = []
    while True:
        size = int((await reader.readline()).split(b";")[0].strip() or b"0", 16)
        if size == 0:
            while (await reader.readline()) not in (b"\r\n", b"\n", b""):  # trailers
                pass
            return b"".join(parts)
        parts.append(await reader.readexactly(size))
        await reader.readline()


async def handle_connection(proxy: Proxy, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
    """Serve one client connection: requests one after the other (keep-alive) until it closes."""
    try:
        while True:
            line = await reader.readline()
            if not line.strip():
                break
            method, target, version = line.decode("latin-1").rstrip("\r\n").split(" ", 2)
            headers: list[tuple[str, str]] = []
            while (h := await reader.readline()) not in (b"\r\n", b"\n", b""):
                k, _, v = h.decode("latin-1").partition(":")
                headers.append((k.strip(), v.strip()))
            low = {k.lower(): v.lower() for k, v in headers}
            if "chunked" in low.get("transfer-encoding", ""):
                body = await _read_chunked(reader)
            else:
                n = int(low.get("content-length") or 0)
                body = await reader.readexactly(n) if n else b""
            conn = low.get("connection", "")
            keep = "close" not in conn if version == "HTTP/1.1" else "keep-alive" in conn
            await proxy.handle(method, target, headers, body, SocketSink(writer, keep))
            if not keep:
                break
    except (asyncio.IncompleteReadError, ConnectionError, ValueError, httpx.HTTPError):
        pass  # client went away, sent garbage, or the engine broke mid-stream: drop the connection
    finally:
        writer.close()
        with contextlib.suppress(Exception):
            await writer.wait_closed()


async def serve(proxy: Proxy, host: str, port: int) -> asyncio.Server:
    return await asyncio.start_server(
        lambda r, w: handle_connection(proxy, r, w), host, port, limit=1 << 20, backlog=4096
    )

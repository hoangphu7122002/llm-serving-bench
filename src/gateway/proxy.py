"""HTTP side of the replica router: a small asyncio HTTP/1.1 reverse proxy in front of N engines.

    proxy = Proxy(Router(2, "least_loaded"), ["http://127.0.0.1:30001", "http://127.0.0.1:30002"])
    server = await serve(proxy, "127.0.0.1", 8000)        # python -m cli.route … runs exactly this

- Every request goes to the replica the Router picks; the engine's response bytes are written to the client
  as they arrive (chunked transfer), so SSE token streaming and its timing pass through unchanged.
- In-flight accounting: Router.started() before the upstream call, Router.finished() when the response is
  fully streamed, failed, or the client went away (always, in a finally).
- Own endpoints: GET /health (the router is up; the launcher checks the engines itself) and GET /router/stats.
- An engine that cannot be reached → 502 with a JSON error (the load generator counts it as a failed request).
- Admission control (`admit`, length_aware only, note 16 §9.2): a request whose group is at its in-flight cap
  → 503 with Retry-After, no upstream call, no started() / finished(); logged with status 503 ("rejected").
  The load generator counts it as a FAILED request (it stays in the attainment denominator).
- Optional request log (JSONL, one line per request): replica, estimated prompt tokens, in-flight at pick,
  status, time to first upstream byte and total time — to check balance and the router's own delay.
- Policy pd (prefill / decode disaggregation, note 17): a JSON POST goes to one prefill AND one decode
  replica at once, both with the same body plus bootstrap_host / bootstrap_port (the prefill replica's) /
  bootstrap_room (random), as SGLang's own PD router does. The decode replica's stream is the answer; the
  prefill replica's response is read to the end and dropped (closing it early would abort the prefill).
  A prefill that fails before the decode side sent its first byte ends the request with 502 (no 5-min
  wait for a KV that never comes). The log adds the prefill replica, its status and its total time.
  fake_transfer: bootstrap_host is SGLang's FAKE_BOOTSTRAP_HOST, so both sides skip the KV transfer.
  pd_protocol "vllm" | "vllm-mooncake": vLLM's PD protocols instead (gateway/vllm_pd_proxy.py, note 19).
Stdlib asyncio for the server, httpx (already in the `bench` group) for the upstream side: no new dependency.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import random
import time
from collections.abc import Sequence
from http import HTTPStatus
from typing import IO, Protocol

import httpx

from gateway.policies import FAKE_BOOTSTRAP_HOST, Router, StreamWatch, with_bootstrap
from gateway.vllm_pd_proxy import handle_vllm_pd

PD_PROTOCOLS = ("sglang", "vllm", "vllm-mooncake")  # whose PD request flow (vllm*: gateway/vllm_pd_proxy.py)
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
        bootstrap_ports: Sequence[int | None] | None = None,
        rng: random.Random | None = None,
        pd_protocol: str = "sglang",
        fake_transfer: bool = False,
    ):
        if len(upstreams) != router.n:
            raise ValueError(f"{len(upstreams)} upstreams for a router of {router.n} replicas")
        if pd_protocol not in PD_PROTOCOLS:
            raise ValueError(f"pd_protocol {pd_protocol!r} not in {PD_PROTOCOLS}")
        self.pd_protocol, self.pd_state = pd_protocol, {}
        self.fake_transfer = fake_transfer  # SGLang pd: send FAKE_BOOTSTRAP_HOST, no KV moves (note 18)
        if (
            router.policy == "pd" and pd_protocol != "vllm"
        ):  # one bootstrap port per prefill replica, in order
            ports = list(bootstrap_ports or [])
            if len(ports) != router.n or any(
                (p is None) != (r == "decode") for p, r in zip(ports, router.roles, strict=False)
            ):
                raise ValueError(f"pd: bootstrap ports {ports} do not match roles {router.roles}")
        self.bootstrap_ports = list(bootstrap_ports or [])
        self.rng = rng or random.Random()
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
        if self.router.policy == "pd" and method == "POST":
            try:
                obj = json.loads(body) if body else None
            except (ValueError, UnicodeDecodeError):
                obj = None
            if isinstance(obj, dict) and self.pd_protocol != "sglang":
                return await handle_vllm_pd(self, method, target, headers, obj, out)
            if isinstance(obj, dict):
                return await self._handle_pd(method, target, headers, obj, out)
        info = self._info(method, headers, body)
        i = self.router.pick(info)
        in_flight = list(self.router.in_flight)
        if not self.router.admit(i, info):  # admission control: the group is at its cap → 503, no upstream
            return await self._reject(path, i, info, in_flight, out)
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

    async def _reject(self, path: str, i: int, info, in_flight: list[int], out: Sink) -> None:
        """Refuse a request admission control did not admit: 503 + Retry-After, logged with status 503.
        started() / finished() are never called: the replica's in-flight count is untouched."""
        t0 = time.perf_counter()
        retry = self.router.retry_after_s
        group = self.router.group_of(i)
        try:
            await out.start(
                503,
                [
                    ("content-type", "application/json"),
                    ("retry-after", str(retry)),
                    ("x-router-replica", str(i)),
                ],
            )
            await out.write(json.dumps({"error": f"overloaded: {group} group at its in-flight cap"}).encode())
            await out.end()
        finally:
            if self.log:
                line = {"t": round(t0, 4), "path": path, "replica": i, "tok": info.prompt_tokens}
                line |= {"in_flight": in_flight, "status": 503, "rejected": True, "group": group}
                line |= {"first_s": None, "total_s": round(time.perf_counter() - t0, 4)}
                self.log.write(json.dumps(line) + "\n")

    async def _drain(self, i: int, req: httpx.Request) -> tuple[int, float]:
        """Prefill side of a pd request: send, read the whole response, drop it. (status, seconds)."""
        t0 = time.perf_counter()
        try:
            resp = await self.clients[i].send(req)  # not streamed: read to the end, then closed
            return resp.status_code, time.perf_counter() - t0
        except httpx.HTTPError:
            return 502, time.perf_counter() - t0

    async def _handle_pd(self, method: str, target: str, headers, obj: dict, out: Sink):
        """One request over a prefill and a decode replica (SGLang PD bootstrap protocol, note 17)."""
        path = target.split("?", 1)[0]
        p, d = self.router.pick_pd(self.router.info(obj))
        in_flight = list(self.router.in_flight)
        room = self.rng.getrandbits(63)
        host = FAKE_BOOTSTRAP_HOST if self.fake_transfer else httpx.URL(self.upstreams[p]).host
        data = json.dumps(with_bootstrap(obj, host, self.bootstrap_ports[p], room)).encode()
        fwd = [(k, v) for k, v in headers if k.lower() not in HOP]
        t0 = time.perf_counter()
        status, t_first, pre_result = 0, None, None
        watch, error = StreamWatch(), None
        self.router.started(p)
        self.router.started(d)
        pre = asyncio.ensure_future(
            self._drain(p, self.clients[p].build_request(method, target, headers=fwd, content=data))
        )
        # released by a callback: it runs even when the task is cancelled before it ever started
        pre.add_done_callback(lambda _: self.router.finished(p))
        try:
            try:
                resp = await self.clients[d].send(
                    self.clients[d].build_request(method, target, headers=fwd, content=data), stream=True
                )
            except httpx.HTTPError as e:
                status = 502
                error = f"decode replica {d} unreachable: {type(e).__name__}"
                return await _send_json(out, 502, {"error": error})
            try:
                chunks = resp.aiter_raw().__aiter__()
                first = asyncio.ensure_future(_next(chunks))
                await asyncio.wait({first, pre}, return_when=asyncio.FIRST_COMPLETED)
                if not first.done() and pre.result()[0] != 200:  # no KV will come: fail now
                    first.cancel()
                    status = 502
                    error = f"prefill replica {p} answered {pre.result()[0]}"
                    return await _send_json(out, 502, {"error": error})
                chunk = await first
                status = resp.status_code
                head = [(k, v) for k, v in resp.headers.multi_items() if k.lower() not in HOP]
                await out.start(status, head + [("x-router-replica", str(d)), ("x-router-prefill", str(p))])
                while chunk is not None:
                    if t_first is None:
                        t_first = time.perf_counter()
                    await out.write(chunk)
                    watch.feed(chunk)
                    chunk = await _next(chunks)
                await out.end()
                error = watch.result() if status == 200 else f"decode replica {d} answered {status}"
            finally:
                await resp.aclose()
            pre_result = await pre  # normally done long before the last decode token
        finally:
            self.router.finished(d)
            if not pre.done():  # failure / client gone: stop the prefill side too
                pre.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await pre
            elif pre_result is None and not pre.cancelled():
                pre_result = pre.result()
            if error is None and pre_result is not None and pre_result[0] != 200:
                error = f"prefill replica {p} answered {pre_result[0]}"
            http_status = status
            if error and status == 200:  # the stream failed after its 200 went out: log the real outcome
                status = 502
            if self.log:
                self.log.write(
                    json.dumps(
                        {
                            "t": round(t0, 4),
                            "path": path,
                            "replica": d,
                            "prefill": p,
                            "room": room,
                            "in_flight": in_flight,
                            "status": status,
                            "http_status": http_status,
                            "error": error,
                            "tokens": watch.tokens,
                            "prefill_status": None if pre_result is None else pre_result[0],
                            "prefill_s": None if pre_result is None else round(pre_result[1], 4),
                            "first_s": None if t_first is None else round(t_first - t0, 4),
                            "total_s": round(time.perf_counter() - t0, 4),
                        }
                    )
                    + "\n"
                )


async def _next(chunks) -> bytes | None:
    """The next raw chunk of a response, None at its end."""
    try:
        return await chunks.__anext__()
    except StopAsyncIteration:
        return None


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

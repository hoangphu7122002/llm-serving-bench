"""HTTP side of vLLM prefill / decode disaggregation in the replica router (note 19). Proxy
(gateway/adapters.py) calls handle_vllm_pd for a JSON POST when it runs with pd_protocol "vllm" or
"vllm-mooncake"; SGLang's flow (Proxy._handle_pd) is untouched.

  vllm           NixlConnector / NixlPushConnector (vLLM's toy_proxy_server.py protocol, sequential):
                 1. prefill replica: the body with stream false, max_tokens 1, kv_transfer_params
                    {do_remote_decode: true, …} (gateway.vllm_pd.prefill_body); read the whole JSON answer.
                    Not 200 / unreachable → 502 to the client at once (no decode request is sent).
                 2. decode replica: the ORIGINAL body + the answer's kv_transfer_params; its response (SSE
                    stream or JSON) goes to the client byte for byte as it arrives. No kv_transfer_params in
                    the prefill answer → the decode engine prefills itself (as the toy proxy); logged as
                    "kv": false.
  vllm-mooncake  MooncakeConnector (mooncake_connector_proxy.py protocol, concurrent like SGLang's):
                 remote_engine_id from GET http://<prefill host>:<bootstrap port>/query once per prefill
                 replica (cached); then both sides at once with one transfer_id; the prefill answer is
                 drained and dropped; a prefill that fails before the decode side's first byte → 502
                 (vllm#55870: the decode request would otherwise wait for KV that never comes).
Both send the same X-Request-Id to both sides. In-flight accounting: the prefill replica while its request
runs, the decode replica while its response streams. Log line (JSONL) per request: replica (decode), prefill,
rid, in_flight, status, prefill_status, prefill_s, kv (kv_transfer_params came back; vllm only), first_s
(first answer byte, from arrival = TTFT seen by the router), decode_first_s (from the decode request),
total_s, error.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
import uuid

import httpx

from gateway.vllm_pd import decode_body, engine_id_of, mooncake_params, prefill_body

# gateway/adapters.py's hop-by-hop set (not imported: adapters imports this module) + our own X-Request-Id
HOP = {"connection", "keep-alive", "proxy-connection", "transfer-encoding", "content-length", "te", "trailer",
       "upgrade", "host", "x-request-id"}  # fmt: skip


async def handle_vllm_pd(proxy, method: str, target: str, headers, obj: dict, out) -> None:
    if proxy.pd_protocol == "vllm-mooncake":
        return await _mooncake(proxy, method, target, headers, obj, out)
    return await _nixl(proxy, method, target, headers, obj, out)


def _record(proxy, target: str, p: int, d: int, rid: str) -> dict:
    return {
        "t": round(time.perf_counter(), 4),
        "path": target.split("?", 1)[0],
        "replica": d,
        "prefill": p,
        "rid": rid,
        "in_flight": list(proxy.router.in_flight),
        "status": 0,
        "prefill_status": None,
        "prefill_s": None,
        "kv": None,
        "first_s": None,
        "decode_first_s": None,
        "total_s": None,
        "error": None,
    }


def _write_log(proxy, rec: dict, t0: float) -> None:
    if proxy.log:
        rec["total_s"] = round(time.perf_counter() - t0, 4)
        proxy.log.write(json.dumps(rec) + "\n")


async def _send_json(out, status: int, obj: dict) -> None:
    await out.start(status, [("content-type", "application/json")])
    await out.write(json.dumps(obj).encode())
    await out.end()


async def _stream(resp: httpx.Response, chunks, first, out, rec: dict, d: int, p: int, t0: float, t1: float):
    """Pass the decode response through (status, headers, every raw chunk as it comes). `chunks` = its raw
    chunk iterator, `first` = an already started read of the first chunk (or None)."""
    rec["status"] = resp.status_code
    head = [(k, v) for k, v in resp.headers.multi_items() if k.lower() not in HOP]
    chunk = await first if first is not None else await _next(chunks)
    await out.start(resp.status_code, head + [("x-router-replica", str(d)), ("x-router-prefill", str(p))])
    err = b""
    while chunk is not None:
        if rec["first_s"] is None:
            now = time.perf_counter()
            rec["first_s"], rec["decode_first_s"] = round(now - t0, 4), round(now - t1, 4)
        if resp.status_code != 200 and len(err) < 300:
            err += chunk
        await out.write(chunk)
        chunk = await _next(chunks)
    await out.end()
    if err:
        rec["error"] = f"decode replica {d} answered {resp.status_code}: {err[:300].decode(errors='replace')}"


async def _nixl(proxy, method: str, target: str, headers, obj: dict, out) -> None:
    router = proxy.router
    p, d = router.pick_pd(router.info(obj))
    rid = uuid.uuid4().hex
    rec = _record(proxy, target, p, d, rid)
    fwd = [(k, v) for k, v in headers if k.lower() not in HOP] + [("X-Request-Id", rid)]
    t0 = time.perf_counter()
    kv, error = None, None
    router.started(p)
    try:
        data = json.dumps(prefill_body(obj)).encode()
        resp = await proxy.clients[p].request(method, target, headers=fwd, content=data)
        rec["prefill_status"] = resp.status_code
        if resp.status_code != 200:
            error = f"prefill replica {p} answered {resp.status_code}: {resp.text[:300]}"
        else:
            with contextlib.suppress(ValueError):
                answer = resp.json()
                kv = answer.get("kv_transfer_params") if isinstance(answer, dict) else None
    except httpx.HTTPError as e:
        rec["prefill_status"], error = 502, f"prefill replica {p} unreachable: {type(e).__name__}"
    finally:
        router.finished(p)
        rec["prefill_s"] = round(time.perf_counter() - t0, 4)
    if error:
        rec["status"], rec["error"] = 502, error
        try:
            await _send_json(out, 502, {"error": error})
        finally:
            _write_log(proxy, rec, t0)
        return
    rec["kv"] = bool(kv)
    data = json.dumps(decode_body(obj, kv)).encode()
    router.started(d)
    t1 = time.perf_counter()
    try:
        try:
            resp = await proxy.clients[d].send(
                proxy.clients[d].build_request(method, target, headers=fwd, content=data), stream=True
            )
        except httpx.HTTPError as e:
            rec["status"], rec["error"] = 502, f"decode replica {d} unreachable: {type(e).__name__}"
            return await _send_json(out, 502, {"error": rec["error"]})
        try:
            await _stream(resp, resp.aiter_raw().__aiter__(), None, out, rec, d, p, t0, t1)
        finally:
            await resp.aclose()  # client gone mid-stream → the decode engine sees the disconnect and aborts
    finally:
        router.finished(d)
        _write_log(proxy, rec, t0)


async def _engine_id(proxy, p: int) -> str:
    """remote_engine_id of prefill replica p (its Mooncake bootstrap server), fetched once."""
    ids = proxy.pd_state.setdefault("engine_ids", {})
    if p not in ids:
        url = f"http://{httpx.URL(proxy.upstreams[p]).host}:{proxy.bootstrap_ports[p]}/query"
        r = await proxy.clients[p].get(url, timeout=10)
        r.raise_for_status()
        ids[p] = engine_id_of(r.json())
    return ids[p]


async def _mooncake(proxy, method: str, target: str, headers, obj: dict, out) -> None:
    router = proxy.router
    p, d = router.pick_pd(router.info(obj))
    rid = uuid.uuid4().hex
    rec = _record(proxy, target, p, d, rid)
    fwd = [(k, v) for k, v in headers if k.lower() not in HOP] + [("X-Request-Id", rid)]
    t0 = time.perf_counter()
    try:
        eid = await _engine_id(proxy, p)
    except (httpx.HTTPError, ValueError) as e:
        rec["status"] = 502
        rec["error"] = f"prefill replica {p} bootstrap server: {type(e).__name__}: {str(e)[:200]}"
        try:
            await _send_json(out, 502, {"error": rec["error"]})
        finally:
            _write_log(proxy, rec, t0)
        return
    addr = f"http://{httpx.URL(proxy.upstreams[p]).host}:{proxy.bootstrap_ports[p]}"
    pre_params, dec_params = mooncake_params(f"xfer-{rid}", addr, eid)
    pre_data = json.dumps(prefill_body(obj, pre_params)).encode()
    dec_data = json.dumps(decode_body(obj, dec_params)).encode()
    router.started(p)
    router.started(d)
    pre = asyncio.ensure_future(
        proxy._drain(p, proxy.clients[p].build_request(method, target, headers=fwd, content=pre_data))
    )
    pre.add_done_callback(lambda _: router.finished(p))  # runs even when cancelled before it started
    t1 = time.perf_counter()
    try:
        try:
            resp = await proxy.clients[d].send(
                proxy.clients[d].build_request(method, target, headers=fwd, content=dec_data), stream=True
            )
        except httpx.HTTPError as e:
            rec["status"], rec["error"] = 502, f"decode replica {d} unreachable: {type(e).__name__}"
            return await _send_json(out, 502, {"error": rec["error"]})
        try:
            chunks = resp.aiter_raw().__aiter__()
            first = asyncio.ensure_future(_next(chunks))
            await asyncio.wait({first, pre}, return_when=asyncio.FIRST_COMPLETED)
            if not first.done() and pre.result()[0] != 200:  # no KV will come: fail now
                first.cancel()
                rec["status"] = 502
                rec["error"] = f"prefill replica {p} answered {pre.result()[0]}"
                return await _send_json(out, 502, {"error": rec["error"]})
            await _stream(resp, chunks, first, out, rec, d, p, t0, t1)
        finally:
            await resp.aclose()
        await pre  # normally done long before the last decode token; closing it early would abort the prefill
    finally:
        router.finished(d)
        if not pre.done():
            pre.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await pre
        if pre.done() and not pre.cancelled():
            rec["prefill_status"], secs = pre.result()
            rec["prefill_s"] = round(secs, 4)
        _write_log(proxy, rec, t0)


async def _next(chunks) -> bytes | None:
    try:
        return await chunks.__anext__()
    except StopAsyncIteration:
        return None

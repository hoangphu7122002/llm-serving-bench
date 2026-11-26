"""A fake OpenAI-style engine as a raw ASGI app (no dependencies): streams SSE like SGLang / vLLM.

Behaviour is set per request (body fields `ttft_ms`, `tpot_ms`, `max_tokens`) so one deployment serves every
probe of note 34. Every chunk carries `container` (the id of the process that served it) so a client can see
how Modal spread the calls. GET /health, GET /whoami.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import uuid

CONTAINER = os.environ.get("MODAL_TASK_ID") or uuid.uuid4().hex[:12]
STARTED = time.time()


def chunk(i: int, text: str, finish: str | None = None) -> bytes:
    body = {
        "id": f"fake-{CONTAINER}",
        "object": "chat.completion.chunk",
        "container": CONTAINER,
        "choices": [{"index": 0, "delta": {"content": text} if text else {}, "finish_reason": finish}],
    }
    return f"data: {json.dumps(body)}\n\n".encode()


async def read_body(receive) -> bytes:
    data = b""
    while True:
        msg = await receive()
        data += msg.get("body", b"")
        if not msg.get("more_body"):
            return data


async def respond(send, status: int, body: bytes, ctype: bytes = b"application/json") -> None:
    await send({"type": "http.response.start", "status": status, "headers": [(b"content-type", ctype)]})
    await send({"type": "http.response.body", "body": body})


async def app(scope, receive, send) -> None:
    if scope["type"] != "http":
        return
    path, method = scope["path"], scope["method"]
    if path == "/health":
        await respond(send, 200, json.dumps({"ok": True}).encode())
    elif path == "/whoami":
        info = {"container": CONTAINER, "uptime_s": round(time.time() - STARTED, 1)}
        await respond(send, 200, json.dumps(info).encode())
    elif path == "/v1/chat/completions" and method == "POST":
        req = json.loads(await read_body(receive) or b"{}")
        n = int(req.get("max_tokens", 16))
        ttft, tpot = float(req.get("ttft_ms", 200)) / 1000, float(req.get("tpot_ms", 30)) / 1000
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"text/event-stream")],
            }
        )
        await asyncio.sleep(ttft)
        for i in range(n):
            if i:
                await asyncio.sleep(tpot)
            await send({"type": "http.response.body", "body": chunk(i, "x"), "more_body": True})
        final = chunk(n, "", "length") + b"data: [DONE]\n\n"
        await send({"type": "http.response.body", "body": final})
    else:
        await respond(send, 404, b'{"error": "not found"}')

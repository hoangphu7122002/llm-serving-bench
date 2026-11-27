"""An in-process fake OpenAI-compatible LLM server for bench tests (no GPU, no network).

Streams chat completions as SSE with real delays: `prefill_s` before the first token, `decode_s`
between tokens. Records every request and the peak number of requests in flight.
With `clock=VirtualClock()` the delays advance that clock instead of sleeping: a test that patches the
client's clock to it gets exact timestamps, whatever the CPU load.
"""

from __future__ import annotations

import asyncio
import json

import httpx


class VirtualClock:
    """A clock only the fake server moves: `now()` stands in for time.perf_counter, `sleep(d)` adds d."""

    def __init__(self, t: float = 0.0):
        self.t = t

    def now(self) -> float:
        return self.t

    async def sleep(self, d: float) -> None:
        self.t += d
        await asyncio.sleep(0)  # still yield, like a real sleep


class FakeLLM:
    def __init__(
        self,
        prefill_s: float = 0.05,
        decode_s: float = 0.01,
        fail_with: int | None = None,
        cached_tokens: int | None = None,
        abort_with: str | None = None,
        clock: VirtualClock | None = None,
        headers: dict[str, str] | None = None,
    ):
        self.sleep = clock.sleep if clock else asyncio.sleep
        # "error" | "abort" | "empty": a 200 whose stream fails (SGLang PD, note 18)
        self.abort_with = abort_with
        self.prefill_s, self.decode_s, self.fail_with = prefill_s, decode_s, fail_with
        self.cached_tokens = cached_tokens  # reported like SGLang's --enable-cache-report when set
        self.headers = headers or {}  # extra response headers, e.g. the replica router's x-router-replica
        self.requests: list[dict] = []
        self.active = 0
        self.max_active = 0

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    async def _handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        if self.fail_with:
            return httpx.Response(self.fail_with, json={"error": "overloaded"})
        head = {"content-type": "text/event-stream", **self.headers}
        return httpx.Response(200, headers=head, content=self._stream(body))

    async def _stream(self, body: dict):
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            await self.sleep(self.prefill_s)
            if self.abort_with == "error":
                yield b'data: {"error": {"message": "KV transfer failed", "code": 500}}\n\n'
                yield b"data: [DONE]\n\n"
                return
            if self.abort_with in ("abort", "empty"):
                fin = {"type": "abort", "message": "kv failed"} if self.abort_with == "abort" else "stop"
                chunk = {"choices": [{"index": 0, "delta": {}, "finish_reason": fin}]}
                yield f"data: {json.dumps(chunk)}\n\n".encode()
                yield b"data: [DONE]\n\n"
                return
            n = body.get("max_tokens", 16)
            for i in range(n):
                if i:
                    await self.sleep(self.decode_s)
                chunk = {"choices": [{"index": 0, "delta": {"content": f"t{i} "}}]}
                yield f"data: {json.dumps(chunk)}\n\n".encode()
            usage = {"prompt_tokens": 0, "completion_tokens": n}
            if self.cached_tokens is not None:
                usage["prompt_tokens_details"] = {"cached_tokens": self.cached_tokens}
            yield f"data: {json.dumps({'choices': [], 'usage': usage})}\n\n".encode()
            yield b"data: [DONE]\n\n"
        finally:
            self.active -= 1

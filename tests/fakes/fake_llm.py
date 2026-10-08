"""An in-process fake OpenAI-compatible LLM server for bench tests (no GPU, no network).

Streams chat completions as SSE with real delays: `prefill_s` before the first token, `decode_s`
between tokens. Records every request and the peak number of requests in flight.
"""

from __future__ import annotations

import asyncio
import json

import httpx


class FakeLLM:
    def __init__(
        self,
        prefill_s: float = 0.05,
        decode_s: float = 0.01,
        fail_with: int | None = None,
        cached_tokens: int | None = None,
    ):
        self.prefill_s, self.decode_s, self.fail_with = prefill_s, decode_s, fail_with
        self.cached_tokens = cached_tokens  # reported like SGLang's --enable-cache-report when set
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
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=self._stream(body))

    async def _stream(self, body: dict):
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            await asyncio.sleep(self.prefill_s)
            n = body.get("max_tokens", 16)
            for i in range(n):
                if i:
                    await asyncio.sleep(self.decode_s)
                chunk = {"choices": [{"index": 0, "delta": {"content": f"t{i} "}}]}
                yield f"data: {json.dumps(chunk)}\n\n".encode()
            usage = {"prompt_tokens": 0, "completion_tokens": n}
            if self.cached_tokens is not None:
                usage["prompt_tokens_details"] = {"cached_tokens": self.cached_tokens}
            yield f"data: {json.dumps({'choices': [], 'usage': usage})}\n\n".encode()
            yield b"data: [DONE]\n\n"
        finally:
            self.active -= 1

"""A pool that answers without an engine: SSE like SGLang / vLLM, with a set TTFT and TPOT.
For `make serve-dev`, demos and tests; it needs no GPU and no network."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Mapping

from serve.core.errors import UpstreamError


class FakeUpstream:
    def __init__(
        self,
        ttft_s: float = 0.05,
        tpot_s: float = 0.01,
        tokens: int = 8,
        fail_pools: set[str] = frozenset(),
        fail_status: int | None = 503,
    ):
        self.ttft_s, self.tpot_s, self.tokens, self.fail_pools = ttft_s, tpot_s, tokens, set(fail_pools)
        self.fail_status = fail_status
        self.calls: list[tuple[str, str]] = []

    async def stream(self, pool: str, path: str, body: Mapping) -> AsyncIterator[bytes]:
        self.calls.append((pool, path))
        if pool in self.fail_pools:
            raise UpstreamError(f"{pool} is down", self.fail_status)
        n = int(body.get("max_tokens") or self.tokens)
        await asyncio.sleep(self.ttft_s)
        for i in range(n):
            if i:
                await asyncio.sleep(self.tpot_s)
            chunk = {"pool": pool, "choices": [{"delta": {"content": "x"}}]}
            yield f"data: {json.dumps(chunk)}\n\n".encode()
        yield b"data: [DONE]\n\n"

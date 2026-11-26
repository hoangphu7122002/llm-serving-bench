"""Call an OpenAI-compatible engine over HTTP. Vendor-neutral: Modal, a VM, Kubernetes, a laptop are
all just a base URL per pool. Follows redirects: Modal answers a request older than ~150 s with a 303."""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping

import httpx

from serve.core.errors import UpstreamError


class HttpUpstream:
    def __init__(
        self,
        pools: Mapping[str, str],
        headers: Mapping[str, str] | None = None,
        connect_timeout_s: float = 10.0,
        read_timeout_s: float = 600.0,
        client: httpx.AsyncClient | None = None,
    ):
        """pools: pool name -> base URL, e.g. {'llm-short': 'https://ws--llm-short.modal.run'}."""
        self.pools = {k: v.rstrip("/") for k, v in pools.items()}
        self.headers = dict(headers or {})
        self.client = client or httpx.AsyncClient(
            follow_redirects=True,
            timeout=httpx.Timeout(read_timeout_s, connect=connect_timeout_s),
            limits=httpx.Limits(max_connections=2000, max_keepalive_connections=200),
        )

    async def stream(self, pool: str, path: str, body: Mapping) -> AsyncIterator[bytes]:
        base = self.pools.get(pool)
        if base is None:
            raise UpstreamError(f"no URL configured for pool {pool!r}")
        try:
            async with self.client.stream("POST", base + path, json=dict(body), headers=self.headers) as r:
                if r.status_code != 200:
                    raise UpstreamError((await r.aread())[:200].decode(errors="replace"), r.status_code)
                async for chunk in r.aiter_bytes():
                    yield chunk
        except httpx.HTTPError as e:
            raise UpstreamError(f"{type(e).__name__}: {e}") from e

    async def aclose(self) -> None:
        await self.client.aclose()

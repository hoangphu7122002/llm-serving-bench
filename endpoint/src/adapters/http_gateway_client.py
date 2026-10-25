"""Call the gateway as a client of the endpoint would: OpenAI-style HTTP with a department key and
`X-Priority: batch`, so the call waits behind chat in the shared queue."""

from __future__ import annotations

from collections.abc import Mapping

import httpx


class HttpGatewayClient:
    def __init__(
        self,
        base_url: str,
        keys: Mapping[str, str],
        timeout_s: float = 900.0,
        client: httpx.AsyncClient | None = None,
    ):
        """keys: department -> API key (a batch counts against its own department's fair share)."""
        self.base, self.keys = base_url.rstrip("/"), dict(keys)
        self.client = client or httpx.AsyncClient(timeout=timeout_s, follow_redirects=True)

    async def call(self, department: str, path: str, body: Mapping) -> tuple[int | None, bytes]:
        key = self.keys.get(department)
        if key is None:
            return 401, b'{"error": {"message": "no key configured for this department"}}'
        try:
            r = await self.client.post(
                self.base + path,
                json=dict(body),
                headers={"Authorization": f"Bearer {key}", "X-Priority": "batch"},
            )
        except httpx.HTTPError as e:
            return None, f"{type(e).__name__}: {e}".encode()
        return r.status_code, r.content

    async def aclose(self) -> None:
        await self.client.aclose()

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol


class GatewayClient(Protocol):
    """How a batch worker calls the serving endpoint: through the gateway, at batch priority, so batch work
    only uses spare capacity. Returns (HTTP status, response body); None for the status when the call could
    not be made at all (transport trouble)."""

    async def call(self, department: str, path: str, body: Mapping) -> tuple[int | None, bytes]: ...

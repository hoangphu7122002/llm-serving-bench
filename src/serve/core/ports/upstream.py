from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from typing import Protocol


class Upstream(Protocol):
    """One call to a pool's engine (OpenAI-compatible); yields the response bytes as they arrive.
    Raises serve.core.errors.UpstreamError. Which vendor hosts the engine is the adapter's business."""

    def stream(self, pool: str, path: str, body: Mapping) -> AsyncIterator[bytes]: ...

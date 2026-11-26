from __future__ import annotations

from typing import Protocol


class BlobStore(Protocol):
    """Files of the Batch API (input.jsonl, output.jsonl, errors.jsonl). S3 in production."""

    async def put(self, key: str, data: bytes) -> None: ...

    async def get(self, key: str) -> bytes:
        """Raises KeyError when the key does not exist."""
        ...

    async def exists(self, key: str) -> bool: ...

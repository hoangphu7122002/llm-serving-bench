"""Blobs in a dict: tests and local runs."""

from __future__ import annotations


class InMemoryBlobStore:
    def __init__(self):
        self._data: dict[str, bytes] = {}

    async def put(self, key: str, data: bytes) -> None:
        self._data[key] = data

    async def get(self, key: str) -> bytes:
        return self._data[key]

    async def exists(self, key: str) -> bool:
        return key in self._data

"""API keys held in a dict: tests and local development. Production reads a database or a secret store."""

from __future__ import annotations

from collections.abc import Mapping

from serve.core.identity.principal import Principal


class InMemoryKeyStore:
    def __init__(self, keys: Mapping[str, Principal]):
        self._keys = dict(keys)

    def lookup(self, api_key: str) -> Principal | None:
        return self._keys.get(api_key)

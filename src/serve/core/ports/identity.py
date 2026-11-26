from __future__ import annotations

from typing import Protocol

from serve.core.identity.principal import Principal


class KeyStore(Protocol):
    def lookup(self, api_key: str) -> Principal | None:
        """None for an unknown key."""
        ...

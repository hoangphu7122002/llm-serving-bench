"""What the gateway use case yields. Turning frames into HTTP is the app's job."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Rejected:
    """Nothing was sent to the engine: the app answers with this HTTP status."""

    status: int
    reason: str
    retry_after_s: float | None = None


@dataclass(frozen=True)
class Status:
    """'queued' | 'running': an SSE status event, only for keys that opted in."""

    name: str


@dataclass(frozen=True)
class Data:
    chunk: bytes


@dataclass(frozen=True)
class Failed:
    """Raised after the response began (HTTP 200 is gone): the app writes an SSE error and closes."""

    reason: str


Frame = Rejected | Status | Data | Failed

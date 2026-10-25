"""Errors the core raises or expects from ports. Adapters translate vendor errors into these."""

from __future__ import annotations


class UnknownModel(Exception):
    """The model name matches no route."""


class UpstreamError(Exception):
    """A pool failed to answer. `status` is the HTTP status when there was one."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class NotFound(Exception):
    """A file or batch that does not exist, or belongs to another department (the same answer on purpose)."""


class InvalidRequest(Exception):
    """The caller's request cannot be accepted as it is; the message says what to fix."""

from __future__ import annotations

from typing import Protocol

from serve.core.telemetry.record import RequestRecord


class Telemetry(Protocol):
    def record(self, rec: RequestRecord) -> None: ...

"""Ports: everything the core needs from the outside world, as small Protocols.

A vendor (Modal, AWS, Redis, Prometheus, ...) appears ONLY as an adapter implementing one of these.
Swapping a vendor = writing another adapter and changing one line in an app's composition root.
"""

from core.ports.admission import Admission
from core.ports.blobs import BlobStore
from core.ports.clock import Clock
from core.ports.identity import KeyStore
from core.ports.ratelimit import UsageStore
from core.ports.scaler import Scaler
from core.ports.tasks import TaskQueue
from core.ports.telemetry import Telemetry
from core.ports.upstream import Upstream

__all__ = [
    "Admission",
    "BlobStore",
    "Clock",
    "KeyStore",
    "Scaler",
    "TaskQueue",
    "Telemetry",
    "UsageStore",
    "Upstream",
]

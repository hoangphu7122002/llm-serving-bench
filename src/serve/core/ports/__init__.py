"""Ports: everything the core needs from the outside world, as small Protocols.

A vendor (Modal, AWS, Redis, Prometheus, ...) appears ONLY as an adapter implementing one of these.
Swapping a vendor = writing another adapter and changing one line in an app's composition root.
"""

from serve.core.ports.admission import Admission
from serve.core.ports.blobs import BlobStore
from serve.core.ports.clock import Clock
from serve.core.ports.identity import KeyStore
from serve.core.ports.ratelimit import UsageStore
from serve.core.ports.scaler import Scaler
from serve.core.ports.tasks import TaskQueue
from serve.core.ports.telemetry import Telemetry
from serve.core.ports.upstream import Upstream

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

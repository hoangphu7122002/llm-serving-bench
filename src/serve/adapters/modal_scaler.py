"""Scale pools running on Modal. The ONLY place that imports the Modal SDK (the architecture test).

A pool is a Modal Server (`src/ops/serve/modal/pool.py`, `target_concurrency=0`: Modal never scales it on
load).
`set_replicas` writes `min_containers` and takes effect at once; the replica answers after the engine's own
start-up (~4 min on L4: notes 35 / 38). `ready_replicas` counts the containers "currently registered to serve
requests" (an experimental SDK call that may change: the first GPU session checks it; the fallback is
`Server.stats()`: `container_total_count - container_creating_at_end_count`).
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Mapping

log = logging.getLogger("modal-scaler")


class ModalScaler:
    def __init__(self, servers: Mapping[str, tuple[str, str]], modal_module=None):
        """servers: pool -> (modal app name, server name). `modal_module` is injectable for tests."""
        self.servers = dict(servers)
        if modal_module is None:
            import modal as modal_module  # noqa: PLC0415 (a heavy SDK, needed only when this adapter is used)
        self._modal = modal_module

    def _server(self, pool: str):
        app, name = self.servers[pool]
        return self._modal.Server.from_name(app, name)

    async def set_replicas(self, pool: str, replicas: int) -> None:
        t0 = time.monotonic()
        await asyncio.to_thread(lambda: self._server(pool).update_autoscaler(min_containers=replicas))
        log.info("modal set_replicas %s=%d took %.1fs", pool, replicas, time.monotonic() - t0)

    async def ready_replicas(self, pool: str) -> int:
        t0 = time.monotonic()
        containers = await asyncio.to_thread(lambda: self._server(pool)._experimental_list_containers())
        log.info("modal ready_replicas %s=%d took %.1fs", pool, len(containers), time.monotonic() - t0)
        return len(containers)

"""Scale pools running on Modal. The ONLY place that imports the Modal SDK (the architecture test).

`set_replicas` writes `min_containers` of the pool's Modal function (it takes effect at once; the replica
answers after the engine's own start-up, ~4 min on L4: notes 35 / 38). `ready_replicas` reads the runners
Modal reports; that count may include a container still starting, so treat the health check as the authority.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping


class ModalScaler:
    def __init__(self, functions: Mapping[str, tuple[str, str]], modal_module=None):
        """functions: pool -> (modal app name, function name). `modal_module` is injectable for tests."""
        self.functions = dict(functions)
        if modal_module is None:
            import modal as modal_module  # noqa: PLC0415 (a heavy SDK, needed only when this adapter is used)
        self._modal = modal_module

    def _fn(self, pool: str):
        app, name = self.functions[pool]
        return self._modal.Function.from_name(app, name)

    async def set_replicas(self, pool: str, replicas: int) -> None:
        await asyncio.to_thread(lambda: self._fn(pool).update_autoscaler(min_containers=replicas))

    async def ready_replicas(self, pool: str) -> int:
        stats = await asyncio.to_thread(lambda: self._fn(pool).get_current_stats())
        return int(stats.num_total_runners)

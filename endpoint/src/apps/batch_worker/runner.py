"""The loop around core.batch.BatchWorker: `concurrency` coroutines, each takes one task at a time.
A task that raises is not acked, so the queue delivers it again after its visibility timeout."""

from __future__ import annotations

import asyncio
import logging

from core.batch.worker import BatchWorker

log = logging.getLogger("batch-worker")


class WorkerLoop:
    def __init__(self, worker: BatchWorker, concurrency: int, poll_interval_s: float):
        self.worker, self.concurrency, self.poll_interval_s = worker, concurrency, poll_interval_s
        self._stop = asyncio.Event()

    def stop(self) -> None:
        self._stop.set()

    async def _one(self) -> None:
        while not self._stop.is_set():
            try:
                handled = await self.worker.run_once(max_messages=1)
            except Exception:
                log.exception("task failed; the queue will deliver it again")
                handled = 0
            if not handled:
                await asyncio.sleep(self.poll_interval_s)

    async def run(self) -> None:
        await asyncio.gather(*(self._one() for _ in range(self.concurrency)))

"""Cleans up what no worker will: batches that stopped moving.

  IN_PROGRESS past its 24 h window         -> EXPIRED (nobody pulls a task of it any more)
  IN_PROGRESS, every task counted, idle    -> finalize (the worker died before it moved to FINALIZING)
  FINALIZING, idle                         -> assemble again (the worker died while writing the files)
`claim_stale` lets exactly one sweeper take a batch, so several sweepers or workers can run it at once.
"""

from __future__ import annotations

from serve.core.batch.finalizer import BatchFinalizer
from serve.core.batch.lifecycle import BatchStatus
from serve.core.ports.batches import BatchStore
from serve.core.ports.clock import Clock


class BatchSweeper:
    def __init__(self, store: BatchStore, finalizer: BatchFinalizer, clock: Clock, stale_s: float = 300.0):
        self.store, self.finalizer, self.clock, self.stale_s = store, finalizer, clock, stale_s

    async def sweep(self) -> dict[str, int]:
        done = {"expired": 0, "finalized": 0, "recovered": 0}
        for batch in await self.store.list_active():
            if batch.status == BatchStatus.IN_PROGRESS:
                if self.clock.now() >= batch.expires_at:
                    if await self.store.transition(batch.id, BatchStatus.IN_PROGRESS, BatchStatus.EXPIRED):
                        done["expired"] += 1
                elif batch.done and await self.store.claim_stale(batch.id, batch.status, self.stale_s):
                    await self.finalizer.finalize(batch)
                    done["finalized"] += 1
            elif batch.status == BatchStatus.FINALIZING:
                if await self.store.claim_stale(batch.id, batch.status, self.stale_s):
                    await self.finalizer.assemble(batch)
                    done["recovered"] += 1
        return done

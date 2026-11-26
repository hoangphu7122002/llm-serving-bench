"""Turns the per-task result blobs of a finished batch into output.jsonl and errors.jsonl."""

from __future__ import annotations

import json

from serve.core.batch.files import BatchFiles
from serve.core.batch.lifecycle import BatchStatus
from serve.core.batch.model import Batch
from serve.core.ports.batches import BatchStore
from serve.core.ports.blobs import BlobStore


class BatchFinalizer:
    def __init__(self, store: BatchStore, blobs: BlobStore, files: BatchFiles):
        self.store, self.blobs, self.files = store, blobs, files

    async def finalize(self, batch: Batch) -> None:
        """From IN_PROGRESS: the caller that wins the move to FINALIZING assembles the files."""
        if await self.store.transition(batch.id, BatchStatus.IN_PROGRESS, BatchStatus.FINALIZING):
            await self.assemble(batch)

    async def assemble(self, batch: Batch) -> None:
        """The batch is FINALIZING and this caller owns it. A missing result blob fails the batch: the
        counts say it is done, so something lost data and a person must look."""
        out, err = [], []
        try:
            for task_id in range(batch.total):
                r = json.loads(await self.blobs.get(f"batches/{batch.id}/results/{task_id}.json"))
                (out if r["ok"] else err).append(json.dumps(r["line"]))
        except KeyError:
            await self.store.transition(batch.id, BatchStatus.FINALIZING, BatchStatus.FAILED)
            return
        out_id = await self._write(batch, "output.jsonl", out)
        err_id = await self._write(batch, "errors.jsonl", err)
        await self.store.set_outputs(batch.id, out_id, err_id)
        await self.store.transition(batch.id, BatchStatus.FINALIZING, BatchStatus.COMPLETED)

    async def _write(self, batch: Batch, name: str, lines: list[str]) -> str | None:
        if not lines:
            return None
        return (await self.files.save(batch.owner, name, ("\n".join(lines) + "\n").encode()))["id"]

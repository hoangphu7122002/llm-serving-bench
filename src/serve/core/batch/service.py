"""The Batch API use cases: upload a file, create a batch, read it, cancel it, download results.

The API process only validates and enqueues; workers (core/batch/worker.py) do the calls.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Mapping

from serve.core.batch.files import BatchFiles
from serve.core.batch.lifecycle import BatchLifecycle, BatchStatus
from serve.core.batch.model import Batch
from serve.core.errors import InvalidRequest, NotFound
from serve.core.ports.batches import BatchStore
from serve.core.ports.blobs import BlobStore
from serve.core.ports.clock import Clock
from serve.core.ports.tasks import TaskQueue

ENDPOINTS = ("/v1/chat/completions", "/v1/embeddings")
WINDOW_S = 24 * 3600.0
TASK_QUEUE = "batch-tasks"


class BatchService:
    def __init__(
        self,
        store: BatchStore,
        blobs: BlobStore,
        tasks: TaskQueue,
        clock: Clock,
        max_requests: int = 50_000,
        max_file_bytes: int = 100 * 1024 * 1024,
    ):
        self.store, self.tasks, self.clock = store, tasks, clock
        self.files = BatchFiles(blobs, clock)
        self.max_requests, self.max_file_bytes = max_requests, max_file_bytes
        self.lifecycle = BatchLifecycle()

    # files -------------------------------------------------------------------------------------------
    async def upload_file(self, owner: str, data: bytes, filename: str = "input.jsonl") -> dict:
        if len(data) > self.max_file_bytes:
            raise InvalidRequest(f"file is over {self.max_file_bytes} bytes")
        return await self.files.save(owner, filename, data)

    async def file_content(self, owner: str, file_id: str) -> bytes:
        return await self.files.read(owner, file_id)

    # batches -----------------------------------------------------------------------------------------
    async def create(
        self,
        owner: str,
        input_file_id: str,
        endpoint: str,
        window: str = "24h",
        metadata: Mapping | None = None,
    ) -> Batch:
        if endpoint not in ENDPOINTS:
            raise InvalidRequest(f"endpoint must be one of {ENDPOINTS}")
        if window != "24h":
            raise InvalidRequest("completion_window must be '24h'")
        lines = (await self.files.read(owner, input_file_id)).decode(errors="replace").splitlines()
        requests, errors = self._validate(lines, endpoint)
        now = self.clock.now()
        batch = Batch(
            id=f"batch_{uuid.uuid4().hex[:24]}",
            owner=owner,
            input_file_id=input_file_id,
            endpoint=endpoint,
            status=BatchStatus.VALIDATING,
            created_at=now,
            expires_at=now + WINDOW_S,
            total=len(requests),
            errors=tuple(errors[:10]),
            metadata=dict(metadata or {}),
        )
        if errors:
            await self.store.put(batch)
            await self.store.transition(batch.id, BatchStatus.VALIDATING, BatchStatus.FAILED)
            return await self._get(batch.id)
        await self.store.put(batch)
        for task_id, req in enumerate(requests):
            await self.tasks.send(
                TASK_QUEUE,
                {"batch_id": batch.id, "task_id": task_id, "custom_id": req["custom_id"],
                 "path": endpoint, "body": req["body"], "attempt": 0},
            )  # fmt: skip
        await self.store.transition(batch.id, BatchStatus.VALIDATING, BatchStatus.IN_PROGRESS)
        return await self._get(batch.id)

    def _validate(self, lines: list[str], endpoint: str) -> tuple[list[dict], list[str]]:
        requests, errors, seen = [], [], set()
        lines = [ln for ln in lines if ln.strip()]
        if not lines:
            return [], ["the file has no requests"]
        if len(lines) > self.max_requests:
            return [], [f"more than {self.max_requests} requests"]
        for n, line in enumerate(lines, 1):
            try:
                req = json.loads(line)
            except json.JSONDecodeError:
                errors.append(f"line {n}: not JSON")
                continue
            cid, body = req.get("custom_id"), req.get("body")
            if not isinstance(cid, str) or not cid:
                errors.append(f"line {n}: custom_id is required")
            elif cid in seen:
                errors.append(f"line {n}: duplicate custom_id {cid!r}")
            elif req.get("method") != "POST" or req.get("url") != endpoint:
                errors.append(f"line {n}: method must be POST and url {endpoint}")
            elif not isinstance(body, dict) or not body.get("model"):
                errors.append(f"line {n}: body.model is required")
            else:
                seen.add(cid)
                requests.append({"custom_id": cid, "body": {**body, "stream": False}})
        return requests, errors

    async def get(self, owner: str, batch_id: str) -> Batch:
        batch = await self._get(batch_id)
        if batch.owner != owner:
            raise NotFound(batch_id)
        if batch.status == BatchStatus.IN_PROGRESS and self.clock.now() >= batch.expires_at:
            await self.store.transition(batch_id, BatchStatus.IN_PROGRESS, BatchStatus.EXPIRED)
            batch = await self._get(batch_id)
        return batch

    async def cancel(self, owner: str, batch_id: str) -> Batch:
        batch = await self.get(owner, batch_id)
        if not self.lifecycle.is_terminal(batch.status):
            try:
                self.lifecycle.advance(batch.status, BatchStatus.CANCELLED)
            except ValueError:
                raise InvalidRequest(f"a batch that is {batch.status} cannot be cancelled") from None
            await self.store.transition(batch_id, batch.status, BatchStatus.CANCELLED)
        return await self._get(batch_id)

    async def _get(self, batch_id: str) -> Batch:
        batch = await self.store.get(batch_id)
        if batch is None:
            raise NotFound(batch_id)
        return batch

"""The batch worker: takes tasks from the durable queue, calls the gateway at batch priority, keeps results.

At-least-once: a task is acked only after its result is stored; a task delivered twice stores the same result
twice (one blob per task_id) and is counted once (BatchStore.record). A failure is retried with
backoff and jitter (the task is sent again with a delay), dead-lettered after the last attempt, or kept as
a permanent error.
"""

from __future__ import annotations

import json
from collections.abc import Mapping

from serve.core.batch.files import BatchFiles
from serve.core.batch.finalizer import BatchFinalizer
from serve.core.batch.lifecycle import BatchLifecycle, BatchStatus
from serve.core.batch.model import Batch
from serve.core.batch.retry import DeadLetter, Permanent, Retry, RetryPolicy
from serve.core.batch.service import TASK_QUEUE
from serve.core.ports.batches import BatchStore
from serve.core.ports.blobs import BlobStore
from serve.core.ports.clock import Clock
from serve.core.ports.gateway_client import GatewayClient
from serve.core.ports.tasks import TaskQueue

VALIDATING_RETRY_S = 2.0  # a task of a batch that is still being created comes back after this
VALIDATING_GRACE_S = 300.0  # a batch stuck in VALIDATING longer than this loses its tasks as before


class BatchWorker:
    def __init__(
        self,
        tasks: TaskQueue,
        blobs: BlobStore,
        store: BatchStore,
        gateway: GatewayClient,
        clock: Clock,
        policy: RetryPolicy | None = None,
    ):
        self.tasks, self.blobs, self.store, self.gateway, self.clock = tasks, blobs, store, gateway, clock
        self.files = BatchFiles(blobs, clock)
        self.finalizer = BatchFinalizer(store, blobs, self.files)
        self.policy = policy or RetryPolicy()
        self.lifecycle = BatchLifecycle()

    def _young(self, batch: Batch) -> bool:
        return self.clock.now() - batch.created_at < VALIDATING_GRACE_S

    async def run_once(self, max_messages: int = 10) -> int:
        """Handle what the queue hands over now; returns how many tasks it handled."""
        got = await self.tasks.receive(TASK_QUEUE, max_messages)
        for receipt, task, _ in got:
            await self.handle(receipt, task)
        return len(got)

    async def handle(self, receipt: str, task: Mapping) -> None:
        batch = await self.store.get(task["batch_id"])
        if batch is not None and batch.status == BatchStatus.VALIDATING and self._young(batch):
            # create() queues the tasks before it moves the batch to IN_PROGRESS: a worker that is already
            # polling sees them first. Send the task back instead of dropping it.
            await self.tasks.send(TASK_QUEUE, task, delay_s=VALIDATING_RETRY_S)
            return await self.tasks.ack(TASK_QUEUE, receipt)
        if batch is None or batch.status != BatchStatus.IN_PROGRESS:
            return await self.tasks.ack(TASK_QUEUE, receipt)  # cancelled, expired, failed or unknown: drop it
        if self.clock.now() >= batch.expires_at:
            await self.store.transition(batch.id, BatchStatus.IN_PROGRESS, BatchStatus.EXPIRED)
            return await self.tasks.ack(TASK_QUEUE, receipt)
        status, payload = await self.gateway.call(batch.owner, task["path"], task["body"])
        if status == 200:
            return await self._finish(batch, receipt, task, ok=True, status=200, payload=payload)
        attempt = int(task.get("attempt", 0)) + 1
        decision = self.policy.on_failure(attempt, status)
        if isinstance(decision, Retry):
            await self.tasks.send(TASK_QUEUE, {**task, "attempt": attempt}, delay_s=decision.delay_s)
            return await self.tasks.ack(TASK_QUEUE, receipt)
        if isinstance(decision, DeadLetter):
            await self.tasks.dead_letter(TASK_QUEUE, receipt, task, decision.reason)
            return await self._finish(
                batch, None, task, ok=False, status=status, payload=payload, why=decision.reason
            )
        assert isinstance(decision, Permanent)
        await self._finish(
            batch, receipt, task, ok=False, status=status, payload=payload, why=decision.reason
        )

    async def _finish(
        self, batch: Batch, receipt: str | None, task: Mapping, ok: bool, status: int | None, payload: bytes,
        why: str | None = None,
    ) -> None:  # fmt: skip
        try:
            body = json.loads(payload) if payload else None
        except ValueError:
            body = payload.decode(errors="replace")
        line = {"custom_id": task["custom_id"], "response": {"status_code": status, "body": body}}
        if why:
            line["error"] = {"message": why}
        await self.blobs.put(
            f"batches/{batch.id}/results/{task['task_id']}.json",
            json.dumps({"ok": ok, "line": line}).encode(),
        )
        updated = await self.store.record(batch.id, int(task["task_id"]), ok)
        if receipt is not None:
            await self.tasks.ack(TASK_QUEUE, receipt)
        if updated.done:
            await self.finalizer.finalize(updated)

"""The batch worker: takes tasks from the durable queue, calls the gateway at batch priority, keeps results.

At-least-once: a task is acked only after its result is stored; a task delivered twice stores the same result
twice (one blob per task_id) and is counted once (BatchStore.record). A failure is retried with
backoff and jitter (the task is sent again with a delay), dead-lettered after the last attempt, or kept as
a permanent error.
"""

from __future__ import annotations

import json
from collections.abc import Mapping

from core.batch.files import BatchFiles
from core.batch.lifecycle import BatchLifecycle, BatchStatus
from core.batch.model import Batch
from core.batch.retry import DeadLetter, Permanent, Retry, RetryPolicy
from core.batch.service import TASK_QUEUE
from core.ports.batches import BatchStore
from core.ports.blobs import BlobStore
from core.ports.clock import Clock
from core.ports.gateway_client import GatewayClient
from core.ports.tasks import TaskQueue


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
        self.policy = policy or RetryPolicy()
        self.lifecycle = BatchLifecycle()

    async def run_once(self, max_messages: int = 10) -> int:
        """Handle what the queue hands over now; returns how many tasks it handled."""
        got = await self.tasks.receive(TASK_QUEUE, max_messages)
        for receipt, task, _ in got:
            await self.handle(receipt, task)
        return len(got)

    async def handle(self, receipt: str, task: Mapping) -> None:
        batch = await self.store.get(task["batch_id"])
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
            await self._finalize(updated)

    async def _finalize(self, batch: Batch) -> None:
        """The worker that moved the status to FINALIZING assembles output.jsonl and errors.jsonl."""
        if not await self.store.transition(batch.id, BatchStatus.IN_PROGRESS, BatchStatus.FINALIZING):
            return
        out, err = [], []
        for task_id in range(batch.total):
            r = json.loads(await self.blobs.get(f"batches/{batch.id}/results/{task_id}.json"))
            (out if r["ok"] else err).append(json.dumps(r["line"]))
        out_id = await self._write_file(batch, "output.jsonl", out)
        err_id = await self._write_file(batch, "errors.jsonl", err)
        await self.store.set_outputs(batch.id, out_id, err_id)
        await self.store.transition(batch.id, BatchStatus.FINALIZING, BatchStatus.COMPLETED)

    async def _write_file(self, batch: Batch, name: str, lines: list[str]) -> str | None:
        if not lines:
            return None
        return (await self.files.save(batch.owner, name, ("\n".join(lines) + "\n").encode()))["id"]

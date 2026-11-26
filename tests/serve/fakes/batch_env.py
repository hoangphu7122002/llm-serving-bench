"""A batch API + worker wired in memory with a scripted gateway, for the batch tests."""

import asyncio
import json

from fake_clock import FakeClock
from fake_gateway import FakeGateway

from serve.adapters.memory.batches import InMemoryBatchStore
from serve.adapters.memory.blobs import InMemoryBlobStore
from serve.adapters.memory.tasks import InMemoryTaskQueue
from serve.core.batch.retry import RetryPolicy
from serve.core.batch.service import BatchService
from serve.core.batch.worker import BatchWorker


def req(cid, model="m", url="/v1/chat/completions"):
    return json.dumps(
        {"custom_id": cid, "method": "POST", "url": url, "body": {"model": model, "messages": []}}
    )


class Env:
    def __init__(self, script=None, policy=None):
        self.clock = FakeClock(1_000_000.0)
        self.store, self.blobs, self.tasks = (
            InMemoryBatchStore(self.clock),
            InMemoryBlobStore(),
            InMemoryTaskQueue(),
        )
        self.gateway = FakeGateway(script)
        self.service = BatchService(self.store, self.blobs, self.tasks, self.clock)
        policy = policy or RetryPolicy(max_attempts=3)
        self.worker = BatchWorker(self.tasks, self.blobs, self.store, self.gateway, self.clock, policy)

    def run(self, coro):
        return asyncio.run(coro)

    async def submit(self, *lines, owner="sales"):
        f = await self.service.upload_file(owner, "\n".join(lines).encode())
        return await self.service.create(owner, f["id"], "/v1/chat/completions")

    async def drain(self, rounds=10):
        for _ in range(rounds):
            if not await self.worker.run_once(10):
                break
            await self.tasks.redeliver("batch-tasks")

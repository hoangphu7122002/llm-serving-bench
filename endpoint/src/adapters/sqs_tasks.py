"""Durable batch tasks on SQS, each queue with a dead-letter queue `<name>-dlq`. Vendor: AWS (boto3).

A message that is not acked within the visibility timeout comes back with a higher receive count: the
at-least-once delivery the Batch API relies on (tasks are idempotent). LocalStack works via `endpoint_url`.
In the cloud the queues come from Terraform under a name prefix (`llmep-batch-tasks`): `name_prefix` adds it
and `create_missing=False` only looks the queue up, so the function needs no CreateQueue permission.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping


class SqsTaskQueue:
    def __init__(
        self,
        client=None,
        visibility_timeout_s: int = 300,
        name_prefix: str = "",
        create_missing: bool = True,
        **client_kwargs,
    ):
        if client is None:
            import boto3  # noqa: PLC0415

            client = boto3.client("sqs", **client_kwargs)
        self.client, self.visibility_timeout_s = client, visibility_timeout_s
        self.name_prefix, self.create_missing = name_prefix, create_missing
        self._urls: dict[str, str] = {}

    async def _url(self, queue: str) -> str:
        if queue not in self._urls:
            name = self.name_prefix + queue
            if self.create_missing:
                r = await asyncio.to_thread(
                    self.client.create_queue,
                    QueueName=name,
                    Attributes={"VisibilityTimeout": str(self.visibility_timeout_s)},
                )
            else:
                r = await asyncio.to_thread(self.client.get_queue_url, QueueName=name)
            self._urls[queue] = r["QueueUrl"]
        return self._urls[queue]

    async def send(self, queue: str, task: Mapping, delay_s: float = 0.0) -> str:
        r = await asyncio.to_thread(
            self.client.send_message,
            QueueUrl=await self._url(queue),
            MessageBody=json.dumps(dict(task)),
            DelaySeconds=min(900, int(delay_s)),  # SQS caps a delay at 15 min
        )
        return r["MessageId"]

    async def receive(self, queue: str, max_messages: int = 1) -> list[tuple[str, Mapping, int]]:
        r = await asyncio.to_thread(
            self.client.receive_message,
            QueueUrl=await self._url(queue),
            MaxNumberOfMessages=min(10, max_messages),
            WaitTimeSeconds=0,
            AttributeNames=["ApproximateReceiveCount"],
        )
        return [
            (m["ReceiptHandle"], json.loads(m["Body"]), int(m["Attributes"]["ApproximateReceiveCount"]))
            for m in r.get("Messages", [])
        ]

    async def ack(self, queue: str, receipt: str) -> None:
        await asyncio.to_thread(
            self.client.delete_message, QueueUrl=await self._url(queue), ReceiptHandle=receipt
        )

    async def dead_letter(self, queue: str, receipt: str, task: Mapping, reason: str) -> None:
        """Copy the task to `<queue>-dlq` with the reason, then delete the message from `queue`."""
        await asyncio.to_thread(
            self.client.send_message,
            QueueUrl=await self._url(f"{queue}-dlq"),
            MessageBody=json.dumps(dict(task)),
            MessageAttributes={"reason": {"DataType": "String", "StringValue": reason[:256]}},
        )
        await self.ack(queue, receipt)

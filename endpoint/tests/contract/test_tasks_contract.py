"""The TaskQueue port against the in-memory queue and SQS (moto): delivery, redelivery count, ack, DLQ."""

import asyncio
import json

import boto3
import pytest
from integration import aws, delete_all_queues, localstack_kwargs

from adapters.memory.tasks import InMemoryTaskQueue
from adapters.sqs_tasks import SqsTaskQueue


@pytest.fixture(params=["memory", "sqs", "localstack-sqs"])
def env(request):
    if request.param == "memory":
        q = InMemoryTaskQueue()

        async def dlq(queue):
            return [(dict(t), r) for t, r in q.dead.get(queue, [])]

        yield q, dlq, q.redeliver
        return
    with aws(request.param.startswith("localstack")):
        client = boto3.client("sqs", **localstack_kwargs(request.param.startswith("localstack")))
        delete_all_queues(client)
        q = SqsTaskQueue(client, visibility_timeout_s=0)  # 0: an unacked message is visible again at once

        async def dlq(queue):
            url = client.create_queue(QueueName=f"{queue}-dlq")["QueueUrl"]
            msgs = client.receive_message(QueueUrl=url, MessageAttributeNames=["reason"]).get("Messages", [])
            return [(json.loads(m["Body"]), m["MessageAttributes"]["reason"]["StringValue"]) for m in msgs]

        async def noop(queue):
            return None

        yield q, dlq, noop


def test_send_receive_ack(env):
    q, _, _ = env

    async def go():
        await q.send("jobs", {"n": 1})
        ((receipt, task, count),) = await q.receive("jobs")
        await q.ack("jobs", receipt)
        return task, count, await q.receive("jobs")

    task, count, rest = asyncio.run(go())
    assert (task, count, rest) == ({"n": 1}, 1, [])


def test_an_unacked_message_comes_back_with_a_higher_receive_count(env):
    q, _, make_visible = env

    async def go():
        await q.send("jobs", {"n": 2})
        ((_, _, c1),) = await q.receive("jobs")
        await make_visible("jobs")
        ((_, _, c2),) = await q.receive("jobs")
        return c1, c2

    assert asyncio.run(go()) == (1, 2)


def test_dead_letter_moves_the_task_with_its_reason_and_empties_the_queue(env):
    q, dlq, _ = env

    async def go():
        await q.send("jobs", {"n": 3})
        ((receipt, task, _),) = await q.receive("jobs")
        await q.dead_letter("jobs", receipt, task, "4 attempts, last status 503")
        return await q.receive("jobs"), await dlq("jobs")

    left, dead = asyncio.run(go())
    assert left == [] and dead == [({"n": 3}, "4 attempts, last status 503")]

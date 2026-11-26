"""The TaskQueue port against the in-memory queue and SQS (moto): delivery, redelivery count, ack, DLQ."""

import asyncio
import json

import boto3
import pytest
from integration import aws, delete_all_queues, localstack_kwargs

from serve.adapters.memory.tasks import InMemoryTaskQueue
from serve.adapters.sqs_tasks import SqsTaskQueue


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


def test_a_prefixed_queue_made_elsewhere_is_only_looked_up_never_created():
    from moto import mock_aws

    with mock_aws():
        client = boto3.client("sqs", region_name="us-east-1")
        made = client.create_queue(QueueName="llmep-jobs")["QueueUrl"]  # what Terraform would create
        client.create_queue(QueueName="llmep-jobs-dlq")
        q = SqsTaskQueue(client, name_prefix="llmep-", create_missing=False)

        async def go():
            await q.send("jobs", {"n": 1})
            ((receipt, task, _),) = await q.receive("jobs")
            await q.dead_letter("jobs", receipt, task, "boom")
            return task

        assert asyncio.run(go()) == {"n": 1}
        dlq = client.get_queue_url(QueueName="llmep-jobs-dlq")["QueueUrl"]
        assert client.receive_message(QueueUrl=dlq)["Messages"][0]["Body"] == '{"n": 1}'
        assert [u for u in client.list_queues()["QueueUrls"]] == [made, dlq] or len(
            client.list_queues()["QueueUrls"]
        ) == 2

        missing = SqsTaskQueue(client, name_prefix="llmep-", create_missing=False)
        with pytest.raises(client.exceptions.QueueDoesNotExist):
            asyncio.run(missing.send("nope", {}))

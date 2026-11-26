"""The UsageStore port against the in-memory, the Redis (fake and real) and the DynamoDB (moto) adapter."""

import asyncio

import boto3
import fakeredis
import pytest
from integration import real_redis
from moto import mock_aws

from serve.adapters.dynamo_usage import DynamoUsageStore
from serve.adapters.memory.usage import InMemoryUsageStore
from serve.adapters.redis_usage import RedisUsageStore


@pytest.fixture(params=["memory", "redis", "real-redis", "dynamo"])
def store(request):
    if request.param == "dynamo":
        with mock_aws():
            db = boto3.resource("dynamodb", region_name="us-east-1")
            db.create_table(
                TableName="llmep-admission",
                KeySchema=[{"AttributeName": "pk", "KeyType": "HASH"}],
                AttributeDefinitions=[{"AttributeName": "pk", "AttributeType": "S"}],
                BillingMode="PAY_PER_REQUEST",
            )
            yield DynamoUsageStore(db.Table("llmep-admission"), window_s=10)
    elif request.param == "memory":
        yield InMemoryUsageStore(window_s=10)
    elif request.param == "redis":
        yield RedisUsageStore(fakeredis.FakeAsyncRedis(), window_s=10)
    else:
        yield RedisUsageStore(real_redis(), window_s=10)


def test_window_slides_and_departments_are_separate(store):
    async def go():
        await store.add("a", 1, 100)
        await store.add("a", 2, 105)
        await store.add("b", 1, 106)
        return await store.snapshot(108), await store.snapshot(112)

    first, second = asyncio.run(go())
    assert first == {"a": 3.0, "b": 1.0}
    assert second.get("a") == 2.0 and second.get("b") == 1.0

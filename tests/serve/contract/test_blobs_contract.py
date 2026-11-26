"""The BlobStore port against the in-memory store and S3 (moto)."""

import asyncio
import uuid

import boto3
import pytest
from integration import aws, localstack_kwargs

from serve.adapters.memory.blobs import InMemoryBlobStore
from serve.adapters.s3_blobs import S3BlobStore


@pytest.fixture(params=["memory", "s3", "localstack-s3"])
def store(request):
    if request.param == "memory":
        yield InMemoryBlobStore()
        return
    real = request.param.startswith("localstack")
    with aws(real):
        client = boto3.client("s3", **localstack_kwargs(real))
        client.create_bucket(Bucket="batches" + ("-" + uuid.uuid4().hex[:8] if real else ""))
        yield S3BlobStore(client.list_buckets()["Buckets"][-1]["Name"] if real else "batches", client=client)


def test_put_get_exists_and_missing_key(store):
    async def go():
        assert not await store.exists("b1/input.jsonl")
        await store.put("b1/input.jsonl", b'{"a": 1}\n')
        assert await store.exists("b1/input.jsonl")
        data = await store.get("b1/input.jsonl")
        with pytest.raises(KeyError):
            await store.get("b1/missing")
        return data

    assert asyncio.run(go()) == b'{"a": 1}\n'

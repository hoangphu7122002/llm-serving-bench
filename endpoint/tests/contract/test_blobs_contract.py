"""The BlobStore port against the in-memory store and S3 (moto)."""

import asyncio

import boto3
import pytest
from moto import mock_aws

from adapters.memory.blobs import InMemoryBlobStore
from adapters.s3_blobs import S3BlobStore


@pytest.fixture(params=["memory", "s3"])
def store(request):
    if request.param == "memory":
        yield InMemoryBlobStore()
        return
    with mock_aws():
        client = boto3.client("s3")
        client.create_bucket(Bucket="batches")
        yield S3BlobStore("batches", client=client)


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

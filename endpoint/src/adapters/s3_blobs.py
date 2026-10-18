"""Blobs in S3 (or any S3-compatible store: MinIO, LocalStack). Vendor: AWS (boto3)."""

from __future__ import annotations

import asyncio


class S3BlobStore:
    def __init__(self, bucket: str, client=None, **client_kwargs):
        """`client` is a boto3 S3 client; give `endpoint_url=` in client_kwargs for LocalStack or MinIO."""
        if client is None:
            import boto3  # noqa: PLC0415

            client = boto3.client("s3", **client_kwargs)
        self.bucket, self.client = bucket, client

    async def put(self, key: str, data: bytes) -> None:
        await asyncio.to_thread(self.client.put_object, Bucket=self.bucket, Key=key, Body=data)

    async def get(self, key: str) -> bytes:
        try:
            r = await asyncio.to_thread(self.client.get_object, Bucket=self.bucket, Key=key)
        except self.client.exceptions.NoSuchKey as e:
            raise KeyError(key) from e
        return await asyncio.to_thread(r["Body"].read)

    async def exists(self, key: str) -> bool:
        try:
            await asyncio.to_thread(self.client.head_object, Bucket=self.bucket, Key=key)
        except self.client.exceptions.ClientError:
            return False
        return True

"""Real servers for the contract tests. `make serve-integration` starts them (docker compose) and sets:
  ENDPOINT_REDIS_URL   redis://localhost:6379/15
  ENDPOINT_AWS_URL     http://localhost:4566 (LocalStack: SQS, S3)
Without them the `real-redis` / `localstack-*` cases skip, so `make serve-test` needs no Docker."""

import contextlib
import os

import pytest
from moto import mock_aws


def real_redis():
    url = os.environ.get("ENDPOINT_REDIS_URL")
    if not url:
        pytest.skip("ENDPOINT_REDIS_URL not set (make serve-integration)")
    import redis as sync
    import redis.asyncio as aioredis

    sync.Redis.from_url(url).flushdb()  # one test = one empty database (a db used only by tests)
    return aioredis.Redis.from_url(url)


def localstack_kwargs(real: bool) -> dict:
    if not real:
        return {}
    url = os.environ.get("ENDPOINT_AWS_URL")
    if not url:
        pytest.skip("ENDPOINT_AWS_URL not set (make serve-integration)")
    return {"endpoint_url": url}


@contextlib.contextmanager
def aws(real: bool):
    """moto for the in-process case, nothing for LocalStack (its own server answers)."""
    if real:
        localstack_kwargs(True)  # skips when not configured
        yield
    else:
        with mock_aws():
            yield


def delete_all_queues(client) -> None:
    for url in client.list_queues().get("QueueUrls", []):
        client.delete_queue(QueueUrl=url)

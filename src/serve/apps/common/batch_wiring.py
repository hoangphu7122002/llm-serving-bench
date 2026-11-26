"""Chooses the adapters of the batch state, queue and files from a BatchConfig. Shared by both batch apps,
so the API and the workers cannot disagree about where things live."""

from __future__ import annotations

from serve.adapters.memory.batches import InMemoryBatchStore
from serve.adapters.memory.blobs import InMemoryBlobStore
from serve.adapters.memory.tasks import InMemoryTaskQueue
from serve.apps.common.batch_config import BatchConfig


def _aws_kwargs(section: dict) -> dict:
    return {
        k: v
        for k, v in (("endpoint_url", section.get("endpoint_url")), ("region_name", section.get("region")))
        if v
    }


def build_store(config: BatchConfig, clock, redis_client=None):
    if config.dynamo:
        from serve.adapters.dynamo_batches import DynamoBatchStore

        kw = {k: v for k, v in config.dynamo.items() if k in ("region_name", "endpoint_url")}
        return DynamoBatchStore(clock, table_name=config.dynamo["table"], **kw)
    if config.redis_url or redis_client is not None:
        from serve.adapters.redis_batches import RedisBatchStore

        return (
            RedisBatchStore(redis_client, clock)
            if redis_client is not None
            else RedisBatchStore.from_url(config.redis_url, clock)
        )
    return InMemoryBatchStore(clock)


def build_tasks(config: BatchConfig):
    if config.tasks["backend"] == "sqs":
        from serve.adapters.sqs_tasks import SqsTaskQueue

        vis = config.tasks.get("visibility_timeout_s")  # how long a task a dead worker held stays hidden
        extra = {"visibility_timeout_s": int(vis)} if vis else {}
        extra["name_prefix"] = str(
            config.tasks.get("name_prefix", "")
        )  # cloud queues are named llmep-<queue>
        extra["create_missing"] = bool(config.tasks.get("create_missing", True))  # false: Terraform made them
        return SqsTaskQueue(**extra, **_aws_kwargs(config.tasks))
    return InMemoryTaskQueue()


def build_blobs(config: BatchConfig):
    if config.blobs["backend"] == "s3":
        from serve.adapters.s3_blobs import S3BlobStore

        return S3BlobStore(config.blobs["bucket"], **_aws_kwargs(config.blobs))
    return InMemoryBlobStore()

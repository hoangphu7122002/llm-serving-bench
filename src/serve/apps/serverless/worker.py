"""Lambda handlers of the batch side: the task worker (SQS event) and the sweeper (schedule).

Worker: the SQS trigger hands over the messages (batch size 1: one task per invocation, so the 15-minute
limit is per task, not per batch). Each message goes through `BatchWorker.handle` with its own receipt, so
the worker acks, retries with a delay or dead-letters exactly as in the long-running loop. A message that
raises is reported as failed and the queue delivers it again (the DLQ takes it after maxReceiveCount).
`LLMEP_CONFIG` is the batch YAML (`worker` section, state.backend dynamo).
"""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import os

from serve.apps.batch_worker.entrypoint import build
from serve.apps.common.batch_config import BatchConfig
from serve.core.batch.sweeper import BatchSweeper
from serve.core.batch.worker import BatchWorker

log = logging.getLogger("batch-lambda")


@functools.cache
def _loop():
    return build(BatchConfig.from_file(os.environ["LLMEP_CONFIG"], need="worker"))


async def process(event: dict, worker: BatchWorker) -> dict:
    failures = []
    for record in event["Records"]:
        try:
            await worker.handle(record["receiptHandle"], json.loads(record["body"]))
        except Exception:
            log.exception("task %s failed; the queue will deliver it again", record["messageId"])
            failures.append({"itemIdentifier": record["messageId"]})
    return {"batchItemFailures": failures}


def handler(event, context=None) -> dict:
    return asyncio.run(process(event, _loop().worker))


async def sweep(sweeper: BatchSweeper) -> dict[str, int]:
    done = await sweeper.sweep()
    log.info("sweep: %s", done)
    return done


def sweeper_handler(event=None, context=None) -> dict[str, int]:
    return asyncio.run(sweep(_loop().sweeper))

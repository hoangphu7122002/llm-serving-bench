"""Composition root of the batch worker.

python -m apps.batch_worker.entrypoint --config config/batch.example.yaml
"""

from __future__ import annotations

import argparse
import asyncio

from adapters.http_gateway_client import HttpGatewayClient
from adapters.system_clock import SystemClock
from apps.batch_worker.runner import WorkerLoop
from apps.common.batch_config import BatchConfig
from apps.common.batch_wiring import build_blobs, build_store, build_tasks
from core.batch.sweeper import BatchSweeper
from core.batch.worker import BatchWorker


def build(
    config: BatchConfig, store=None, tasks=None, blobs=None, gateway=None, redis_client=None
) -> WorkerLoop:
    clock = SystemClock()
    store = store or build_store(config, clock, redis_client)
    blobs = blobs or build_blobs(config)
    worker = BatchWorker(
        tasks or build_tasks(config),
        blobs,
        store,
        gateway or HttpGatewayClient(config.gateway_url, config.department_keys),
        clock,
        config.retry,
    )
    sweeper = BatchSweeper(store, worker.finalizer, clock, config.stale_s)
    return WorkerLoop(worker, config.concurrency, config.poll_interval_s, sweeper, config.sweep_interval_s)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    asyncio.run(build(BatchConfig.from_file(a.config, need="worker")).run())


if __name__ == "__main__":
    main()

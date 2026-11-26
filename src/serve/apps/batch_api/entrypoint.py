"""Composition root of the Batch API: the state, queue and file adapters come from the config.

python -m serve.apps.batch_api.entrypoint --config configs/serve/batch.example.yaml
"""

from __future__ import annotations

import argparse
import asyncio

import uvicorn

from serve.adapters.memory.keys import InMemoryKeyStore
from serve.adapters.system_clock import SystemClock
from serve.apps.batch_api.app import BatchApiHttp
from serve.apps.common.batch_config import BatchConfig
from serve.apps.common.batch_wiring import build_blobs, build_store, build_tasks
from serve.core.batch.service import BatchService


def build(config: BatchConfig, store=None, tasks=None, blobs=None, redis_client=None) -> BatchApiHttp:
    """The optional arguments let a test (or an all-in-one local run) share adapters with a worker."""
    clock = SystemClock()
    service = BatchService(
        store or build_store(config, clock, redis_client),
        blobs or build_blobs(config),
        tasks or build_tasks(config),
        clock,
    )
    return BatchApiHttp(service, InMemoryKeyStore(config.keys))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8081)
    a = ap.parse_args()
    app = build(BatchConfig.from_file(a.config, need="api")).build()
    asyncio.run(uvicorn.Server(uvicorn.Config(app, host=a.host, port=a.port)).serve())


if __name__ == "__main__":
    main()

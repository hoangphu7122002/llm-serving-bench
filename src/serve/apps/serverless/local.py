"""The Lambda functions on a laptop (Compose stack `docker/compose.serve-serverless.yml`).

    python -m serve.apps.serverless.local init   --endpoint-url http://dynamodb:8000 --region us-east-1
    python -m serve.apps.serverless.local scaler --config configs/serve/serverless/scaler.yaml --window-s 10
`init` creates the tables on DynamoDB Local. `scaler` is the schedule: it runs the scaler handler's loop
again and again, as EventBridge would every minute, so a new look starts as soon as one window is used.
"""

from __future__ import annotations

import argparse
import asyncio
import logging

from serve.apps.scaler.config import ScalerConfig
from serve.apps.serverless.scaler import run


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("init")
    i.add_argument("--endpoint-url", required=True)
    i.add_argument("--region", required=True)
    s = sub.add_parser("scaler")
    s.add_argument("--config", required=True)
    s.add_argument("--window-s", type=float, required=True)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    if a.cmd == "init":
        from serve.adapters.dynamo_tables import create_tables

        print("created:", create_tables(endpoint_url=a.endpoint_url, region_name=a.region), flush=True)
        return
    config = ScalerConfig.from_file(a.config)

    async def forever() -> None:
        from serve.apps.scaler.entrypoint import build_service

        service = build_service(config)  # one process here: the fake platform keeps its replicas in RAM
        while True:
            await run(config, a.window_s, service)

    asyncio.run(forever())


if __name__ == "__main__":
    main()

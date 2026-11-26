"""Composition root of the scaler: chooses the platform adapter and the state adapter.

    python -m serve.apps.scaler.entrypoint --config configs/serve/scaler.example.yaml
The scaler writes `capacity` into the same store the gateways read, so state.backend must be `redis` or
`dynamo` for any real run (`memory` only works inside one process, as in tests). With `dynamo` its own memory
(cooldowns, hysteresis) is kept there too, so `run_tick` can be a new process every minute.
"""

from __future__ import annotations

import argparse
import asyncio

import uvicorn

from serve.adapters.memory.admission import InMemoryAdmission
from serve.adapters.memory.scaler import InMemoryScaler
from serve.adapters.redis_admission import RedisAdmission
from serve.adapters.system_clock import SystemClock
from serve.apps.scaler.app import ScalerHttp
from serve.apps.scaler.config import ScalerConfig
from serve.core.scaling.policy import ScalingPolicy
from serve.core.scaling.schedule import WarmSchedule
from serve.core.scaling.service import ScalerService


def build_service(config: ScalerConfig, admission=None, scaler=None) -> ScalerService:
    """`admission` / `scaler` let a test inject; else they come from the config."""
    clock, state = SystemClock(), None
    if config.dynamo:
        from serve.adapters.dynamo_admission import DynamoAdmission
        from serve.adapters.dynamo_scaler_state import DynamoScalerState

        kw = {k: v for k, v in config.dynamo.items() if k in ("region_name", "endpoint_url")}
        state = DynamoScalerState(table_name=config.dynamo["table"], **kw)
        if admission is None:
            admission = DynamoAdmission(clock, table=state.table)
    if admission is None:
        admission = (
            RedisAdmission.from_url(config.redis_url, clock) if config.redis_url else InMemoryAdmission(clock)
        )
    if scaler is None:
        targets = {n: p.target for n, p in config.pools.items()}
        if config.platform == "modal":
            from serve.adapters.modal_scaler import ModalScaler

            scaler = ModalScaler({n: tuple(t.split("/", 1)) for n, t in targets.items()})
        elif config.platform == "aws":
            from serve.adapters.aws_scaler import AwsScaler

            scaler = AwsScaler(targets)
        else:
            scaler = InMemoryScaler(instant=True)
    policies = {n: ScalingPolicy(p.rules) for n, p in config.pools.items()}
    return ScalerService(
        policies, scaler, admission, clock, WarmSchedule(config.windows), config.settings, state
    )


async def run_tick(config: ScalerConfig, service: ScalerService | None = None) -> list:
    """One scheduled look (what the scheduled Lambda runs): reconcile, raise the alerts, scale."""
    service = service or build_service(config)
    refused = getattr(service.admission, "refused_since", None)  # only a no-queue ledger counts refusals
    return await service.tick(refused)


def build(config: ScalerConfig, admission=None, scaler=None) -> ScalerHttp:
    return ScalerHttp(build_service(config, admission, scaler), config.reconcile_interval_s)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8090)
    a = ap.parse_args()
    app = build(ScalerConfig.from_file(a.config)).build()
    asyncio.run(uvicorn.Server(uvicorn.Config(app, host=a.host, port=a.port)).serve())


if __name__ == "__main__":
    main()

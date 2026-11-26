"""Lambda handler of the scaler, started by a schedule (EventBridge, every minute).

One invocation = several looks (`ticks`) spread over `LLMEP_TICK_WINDOW_S`, so capacity follows a replica
that has just become ready within seconds, not within a schedule period. What the scaler remembers between
invocations is in DynamoDB (state.backend dynamo). The platform token comes from Parameter Store at the
first invocation (`LLMEP_SSM_ENV=<parameter>=<ENV VAR>,...`), never from the package or the config.
Keep reserved concurrency at 1: one scaler at a time.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import os
import time
from collections.abc import Awaitable, Callable

from serve.apps.scaler.config import ScalerConfig
from serve.apps.scaler.entrypoint import build_service, run_tick

log = logging.getLogger("scaler-lambda")


@functools.cache
def _config() -> ScalerConfig:
    spec = os.environ.get("LLMEP_SSM_ENV")
    if spec:
        from serve.adapters.ssm_params import export_to_env

        export_to_env(dict(pair.split("=", 1) for pair in spec.split(",")))
    return ScalerConfig.from_file(os.environ["LLMEP_CONFIG"])


async def run(
    config: ScalerConfig,
    window_s: float,
    service=None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    now: Callable[[], float] = time.monotonic,
) -> dict:
    """Look, wait `reconcile_interval_s`, look again, until `window_s` is used."""
    service = service or build_service(config)
    end, ticks, applied = now() + window_s, 0, []
    while True:
        out = await run_tick(config, service)
        ticks += 1
        applied += [f"{o.pool}:{o.previous}->{o.target}:{o.reason}" for o in out if o.applied]
        if now() + config.reconcile_interval_s >= end:
            break
        await sleep(config.reconcile_interval_s)
    log.info("scaler: %d ticks, applied %s", ticks, applied)
    return {"ticks": ticks, "applied": applied}


def handler(event=None, context=None) -> dict:
    logging.getLogger().setLevel(logging.INFO)  # Lambda's root logger starts at WARNING
    return asyncio.run(run(_config(), float(os.environ["LLMEP_TICK_WINDOW_S"])))

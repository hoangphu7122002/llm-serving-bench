"""Composition root of the gateway: the ONE place that chooses which adapter fills each port.

    python -m serve.apps.gateway.entrypoint --config configs/serve/example.yaml         # real pools, HTTP
    python -m serve.apps.gateway.entrypoint --config configs/serve/example.yaml --fake  # make serve-dev
Moving a pool to another platform changes the URL in the config, not this file. state.backend picks the
shared state: memory (one copy), redis (queue, fair share) or dynamo (serverless: no waiting queue).
"""

from __future__ import annotations

import argparse
import asyncio

import uvicorn

from serve.adapters.fake_upstream import FakeUpstream
from serve.adapters.http_upstream import HttpUpstream
from serve.adapters.memory.admission import InMemoryAdmission
from serve.adapters.memory.keys import InMemoryKeyStore
from serve.adapters.memory.telemetry import InMemoryTelemetry
from serve.adapters.memory.usage import InMemoryUsageStore
from serve.adapters.prometheus_telemetry import PrometheusTelemetry
from serve.adapters.redis_admission import RedisAdmission
from serve.adapters.redis_usage import RedisUsageStore
from serve.adapters.system_clock import SystemClock
from serve.apps.gateway.app import GatewayHttp
from serve.apps.gateway.config import GatewayConfig
from serve.core.gateway.service import GatewayService


def build(config: GatewayConfig, fake: bool = False, redis_client=None) -> GatewayHttp:
    """`redis_client` lets a test inject a fake Redis; else the adapters use `state.redis_url`."""
    clock = SystemClock()
    if config.state.backend == "redis":
        if redis_client is not None:
            admission, usage = RedisAdmission(redis_client, clock), RedisUsageStore(redis_client)
        else:
            admission = RedisAdmission.from_url(config.state.redis_url, clock)
            usage = RedisUsageStore.from_url(config.state.redis_url)
    elif config.state.backend == "dynamo":
        from serve.adapters.dynamo_admission import DynamoAdmission
        from serve.adapters.dynamo_usage import DynamoUsageStore

        d = config.state.dynamo
        kw = {k: v for k, v in d.items() if k in ("region_name", "endpoint_url")}
        admission = DynamoAdmission(
            clock, table_name=d["table"], batch_reserve=int(d.get("batch_reserve", 0)), **kw
        )
        usage = DynamoUsageStore(admission.table)  # same table: the keys do not overlap
    else:
        admission = InMemoryAdmission(clock)
        usage = InMemoryUsageStore()
    capacity = {n: p.max_in_flight for n, p in config.pools.items()}  # until a scaler writes it
    telemetry = PrometheusTelemetry() if config.telemetry == "prometheus" else InMemoryTelemetry()
    upstream = (
        FakeUpstream()
        if fake
        else HttpUpstream({n: p.url for n, p in config.pools.items()}, config.upstream_headers)
    )
    service = GatewayService(
        keys=InMemoryKeyStore(config.keys),
        usage=usage,
        admission=admission,
        upstream=upstream,
        telemetry=telemetry,
        clock=clock,
        settings=config.settings,
    )

    async def metrics_text() -> str:
        now = clock.now()
        if isinstance(telemetry, PrometheusTelemetry):
            lines = [telemetry.render().decode().rstrip()]
        else:
            lines = [f"requests_total {len(telemetry.records)}"]
        for pool in config.pools:
            st = await admission.stats(pool)
            lines += [
                f'pool_in_flight{{pool="{pool}"}} {st.in_flight}',
                f'pool_capacity{{pool="{pool}"}} {st.capacity}',
                f'pool_queue_depth{{pool="{pool}"}} {st.depth}',
                f'pool_oldest_wait_seconds{{pool="{pool}"}} {st.oldest_wait_s:.3f}',
            ]
            for tier in ("strict", "standard", "relaxed"):
                a = (
                    None
                    if isinstance(telemetry, PrometheusTelemetry)
                    else telemetry.attainment(pool, tier, now)
                )
                if a is not None:
                    lines.append(f'slo_attainment{{pool="{pool}",tier="{tier}"}} {a:.4f}')
        return "\n".join(lines) + "\n"

    async def startup() -> None:
        if config.state.capacity_owner == "scaler":
            return  # the scaler writes capacity; a restarting gateway must not reset it
        for pool, slots in capacity.items():
            await admission.set_capacity(pool, slots)

    return GatewayHttp(service, metrics_text, startup)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--fake", action="store_true", help="answer with the fake upstream (no engine)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    a = ap.parse_args()
    app = build(GatewayConfig.from_file(a.config), a.fake).build()
    asyncio.run(uvicorn.Server(uvicorn.Config(app, host=a.host, port=a.port)).serve())


if __name__ == "__main__":
    main()

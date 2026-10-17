"""Composition root of the gateway: the ONE place that chooses which adapter fills each port.

    python -m apps.gateway.entrypoint --config config/example.yaml          # real pools over HTTP
    python -m apps.gateway.entrypoint --config config/example.yaml --fake   # no engine, no GPU (make dev)
Moving a pool to another platform changes the URL in the config, not this file; a shared Redis queue or
SQS would replace the in-memory adapters here.
"""

from __future__ import annotations

import argparse
import asyncio

import uvicorn

from adapters.fake_upstream import FakeUpstream
from adapters.http_upstream import HttpUpstream
from adapters.memory.admission import InMemoryAdmission
from adapters.memory.keys import InMemoryKeyStore
from adapters.memory.telemetry import InMemoryTelemetry
from adapters.memory.usage import InMemoryUsageStore
from adapters.system_clock import SystemClock
from apps.gateway.app import GatewayHttp
from apps.gateway.config import GatewayConfig
from core.gateway.service import GatewayService


def build(config: GatewayConfig, fake: bool = False) -> GatewayHttp:
    clock = SystemClock()
    admission = InMemoryAdmission(clock, {n: p.max_in_flight for n, p in config.pools.items()})
    telemetry = InMemoryTelemetry()
    upstream = (
        FakeUpstream()
        if fake
        else HttpUpstream({n: p.url for n, p in config.pools.items()}, config.upstream_headers)
    )
    service = GatewayService(
        keys=InMemoryKeyStore(config.keys),
        usage=InMemoryUsageStore(),
        admission=admission,
        upstream=upstream,
        telemetry=telemetry,
        clock=clock,
        settings=config.settings,
    )

    def metrics_text() -> str:
        now = clock.now()
        lines = [f"requests_total {len(telemetry.records)}"]
        for pool in config.pools:
            ledger = admission.ledger(pool)
            lines += [
                f'pool_in_flight{{pool="{pool}"}} {ledger.in_flight}',
                f'pool_queue_depth{{pool="{pool}"}} {ledger.depth}',
                f'pool_oldest_wait_seconds{{pool="{pool}"}} {ledger.oldest_wait_s(now):.3f}',
            ]
            for tier in ("strict", "standard", "relaxed"):
                a = telemetry.attainment(pool, tier, now)
                if a is not None:
                    lines.append(f'slo_attainment{{pool="{pool}",tier="{tier}"}} {a:.4f}')
        return "\n".join(lines) + "\n"

    return GatewayHttp(service, metrics_text)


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

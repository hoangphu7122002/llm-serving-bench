"""The HTTP face of the scaler: the Alertmanager webhook, a state view and the reconcile loop."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from serve.core.scaling.service import ScalerService

log = logging.getLogger("scaler")


class ScalerHttp:
    def __init__(self, service: ScalerService, reconcile_interval_s: float):
        self.service, self.interval = service, reconcile_interval_s

    async def loop(self) -> None:
        while True:
            try:
                await self.service.reconcile()
            except Exception:  # a failed platform call must not stop the loop; the next tick retries
                log.exception("reconcile failed")
            await asyncio.sleep(self.interval)

    def build(self) -> FastAPI:
        @asynccontextmanager
        async def lifespan(_: FastAPI):
            task = asyncio.create_task(self.loop())
            yield
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

        app = FastAPI(title="llm-endpoint scaler", lifespan=lifespan)
        app.add_api_route("/alerts", self.alerts, methods=["POST"])
        app.add_api_route("/reconcile", self.reconcile, methods=["POST"])
        app.add_api_route("/state", self.state, methods=["GET"])
        app.add_api_route("/health", self.health, methods=["GET"])
        return app

    async def alerts(self, request: Request) -> dict:
        """Alertmanager webhook (v4). Each firing alert carries labels `pool` and `signal`."""
        body = await request.json()
        results = []
        for alert in body.get("alerts", []):
            labels = alert.get("labels", {})
            pool, signal = labels.get("pool"), labels.get("signal")
            if alert.get("status") != "firing":
                results.append({"pool": pool, "ignored": "not firing"})
                continue
            try:
                o = await self.service.handle(pool, signal)
            except (KeyError, ValueError) as e:  # a bad label is ours to report, not Alertmanager's to retry
                results.append({"pool": pool, "signal": signal, "ignored": f"unknown {e}"})
                continue
            results.append(
                {
                    "pool": pool,
                    "signal": signal,
                    "from": o.previous,
                    "to": o.target,
                    "reason": o.reason,
                    "applied": o.applied,
                }
            )
        return {"results": results}

    async def reconcile(self) -> dict:
        return {"applied": [o.__dict__ for o in await self.service.reconcile()]}

    async def state(self) -> dict:
        return {"pools": self.service.pools(), "history": [o.__dict__ for o in self.service.history[-20:]]}

    async def health(self) -> dict:
        return {"ok": True}

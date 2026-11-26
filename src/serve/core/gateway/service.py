"""The gateway use case: one request from the API key to the last byte.

    auth -> route -> rate limit -> take a slot (wait <= T in OUR queue, never inside the engine pool) ->
    relay the stream -> give the slot back -> record TTFT / TPOT / queue wait

It yields Frames and knows no web framework, so it is tested with in-memory adapters.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator, Mapping

from serve.core.admission.ticket import Priority, Ticket
from serve.core.errors import UnknownModel
from serve.core.gateway.frames import Failed, Frame, Rejected, Status
from serve.core.gateway.gate import QueueGate, Wait
from serve.core.gateway.relay import StreamRelay, Timing
from serve.core.gateway.settings import GatewaySettings
from serve.core.ports import Admission, Clock, KeyStore, Telemetry, Upstream, UsageStore
from serve.core.ratelimit.limiter import FairShareLimiter
from serve.core.routing.router import Router
from serve.core.telemetry.record import RequestRecord


class GatewayService:
    def __init__(
        self,
        *,
        keys: KeyStore,
        usage: UsageStore,
        admission: Admission,
        upstream: Upstream,
        telemetry: Telemetry,
        clock: Clock,
        settings: GatewaySettings,
    ):
        s = settings
        self.keys, self.usage, self.telemetry, self.clock, self.settings = keys, usage, telemetry, clock, s
        self.router = Router(s.routes)
        self.limiter = FairShareLimiter(s.rate_capacity, s.weights, retry_after_s=s.retry_after_s)
        self.gate = QueueGate(admission, clock, s.status_after_s)
        self.relay = StreamRelay(upstream, s.upstream_retries, s.retry_after_s)

    async def handle(
        self, api_key: str | None, path: str, body: Mapping, priority: Priority = Priority.CHAT
    ) -> AsyncIterator[Frame]:
        now = self.clock.now()
        principal = self.keys.lookup(api_key or "")
        if principal is None:
            yield Rejected(401, "invalid api key")
            return
        try:
            pool = self.router.pool_for(body)
        except UnknownModel:
            yield Rejected(404, f"unknown model {body.get('model')!r}")
            return
        verdict = self.limiter.decide(
            principal.department, await self.usage.snapshot(now), weight=principal.weight
        )
        if not verdict.allowed:
            yield Rejected(429, verdict.reason, verdict.retry_after_s)
            return
        await self.usage.add(principal.department, 1.0, now)

        s = self.settings
        wait_s = s.queue_timeout_s
        if s.cold_start_timeout_s > wait_s and await self.gate.pool_empty(pool):
            wait_s = (
                s.cold_start_timeout_s
            )  # a replica is starting (or about to): wait for it instead of failing
        ticket = Ticket(uuid.uuid4().hex, pool, priority, principal.department, now, now + wait_s)
        began = False  # has the HTTP response begun? (an announced Status frame counts)
        try:
            granted = await self.gate.enter(ticket)
            while not granted:
                state = await self.gate.wait_slice(ticket)
                granted = state is Wait.GRANTED
                if state is Wait.TIMEOUT:
                    break
                if state is Wait.STILL_WAITING and principal.status_frames and not began:
                    began = True
                    yield Status("queued")
            queue_wait = self.clock.now() - now
            if not granted:
                reason = f"pool {pool} is full: waited {wait_s:.0f} s"
                self._record(ticket, 503, queue_wait, None, None)
                yield Failed(reason) if began else Rejected(503, reason, s.retry_after_s)
                return
            if began:
                yield Status("running")
            timing = Timing()
            async for frame in self.relay.run(pool, path, body, timing):
                await self.gate.keepalive(ticket)
                yield frame
            ttft = None if timing.first_s is None else queue_wait + timing.first_s
            self._record(ticket, timing.status, queue_wait, ttft, timing.tpot_s)
        finally:
            await self.gate.leave(ticket)  # also when the client disconnects (the generator is closed)

    def _record(self, t: Ticket, status: int, queue_wait: float, ttft: float | None, tpot: float | None):
        self.telemetry.record(
            RequestRecord(t.pool, t.department, t.priority, status, queue_wait, ttft, tpot, self.clock.now())
        )

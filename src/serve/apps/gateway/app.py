"""The HTTP face of the gateway: an OpenAI-style API over serve.core.gateway.GatewayService."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

from serve.apps.gateway.sse import SseWriter
from serve.core.admission.ticket import Priority
from serve.core.gateway.frames import Frame, Rejected
from serve.core.gateway.service import GatewayService

PATHS = ("/v1/chat/completions", "/v1/embeddings")


class GatewayHttp:
    def __init__(
        self,
        service: GatewayService,
        metrics_text: Callable[[], Awaitable[str]] | None = None,
        on_startup: Callable[[], Awaitable[None]] | None = None,
    ):
        self.service, self.metrics_text, self.on_startup = service, metrics_text, on_startup

    async def startup(self) -> None:
        """What runs once before serving: the slots the config grants until a scaler takes over."""
        if self.on_startup:
            await self.on_startup()

    def build(self) -> FastAPI:
        @asynccontextmanager
        async def lifespan(_: FastAPI):
            await self.startup()
            yield

        app = FastAPI(title="llm-endpoint gateway", lifespan=lifespan)
        for path in PATHS:
            app.add_api_route(path, self._endpoint(path), methods=["POST"])
        app.add_api_route("/health", self.health, methods=["GET"])
        app.add_api_route("/metrics", self.metrics, methods=["GET"])
        return app

    def _endpoint(self, path: str):
        async def endpoint(request: Request):
            return await self.respond(request, path)

        return endpoint

    async def respond(self, request: Request, path: str):
        body = await request.json()
        auth = request.headers.get("authorization", "")
        key = auth.removeprefix("Bearer ").strip() or None
        priority = Priority.BATCH if request.headers.get("x-priority") == "batch" else Priority.CHAT
        frames = self.service.handle(key, path, body, priority)
        first = await anext(frames)
        if isinstance(first, Rejected):
            await frames.aclose()
            return self._error(first)
        media = "text/event-stream" if body.get("stream") else "application/json"
        return StreamingResponse(self._body(first, frames), media_type=media)

    @staticmethod
    async def _body(first: Frame, rest: AsyncIterator[Frame]) -> AsyncIterator[bytes]:
        yield SseWriter.render(first)
        async for frame in rest:
            if isinstance(frame, Rejected):  # cannot change the status any more: close the stream
                break
            yield SseWriter.render(frame)

    @staticmethod
    def _error(r: Rejected) -> JSONResponse:
        headers = {"Retry-After": str(int(r.retry_after_s))} if r.retry_after_s else {}
        return JSONResponse({"error": {"message": r.reason, "code": r.status}}, r.status, headers)

    async def health(self):
        return {"ok": True}

    async def metrics(self):
        return PlainTextResponse(await self.metrics_text() if self.metrics_text else "")

"""The HTTP face of the Batch API: OpenAI-style /v1/files and /v1/batches over core.batch.BatchService."""

from __future__ import annotations

from typing import Annotated

from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, Response

from serve.core.batch.model import Batch
from serve.core.errors import InvalidRequest, NotFound
from serve.core.identity.principal import Principal
from serve.core.ports.identity import KeyStore


def batch_json(b: Batch) -> dict:
    return {
        "id": b.id,
        "object": "batch",
        "endpoint": b.endpoint,
        "input_file_id": b.input_file_id,
        "completion_window": "24h",
        "status": b.status.value,
        "output_file_id": b.output_file_id,
        "error_file_id": b.error_file_id,
        "created_at": int(b.created_at),
        "expires_at": int(b.expires_at),
        "request_counts": b.counts(),
        "errors": {"object": "list", "data": [{"message": m} for m in b.errors]} if b.errors else None,
        "metadata": b.metadata,
    }


class BatchApiHttp:
    def __init__(self, service, keys: KeyStore):
        self.service, self.keys = service, keys

    def build(self) -> FastAPI:
        app = FastAPI(title="llm-endpoint batch api")

        @app.exception_handler(NotFound)
        async def not_found(_: Request, e: NotFound):
            return JSONResponse({"error": {"message": f"no such object: {e}", "code": 404}}, 404)

        @app.exception_handler(InvalidRequest)
        async def invalid(_: Request, e: InvalidRequest):
            return JSONResponse({"error": {"message": str(e), "code": 400}}, 400)

        app.add_api_route("/v1/files", self.upload, methods=["POST"])
        app.add_api_route("/v1/files/{file_id}/content", self.content, methods=["GET"])
        app.add_api_route("/v1/batches", self.create, methods=["POST"])
        app.add_api_route("/v1/batches/{batch_id}", self.get, methods=["GET"])
        app.add_api_route("/v1/batches/{batch_id}/cancel", self.cancel, methods=["POST"])
        app.add_api_route("/health", self.health, methods=["GET"])
        return app

    def _who(self, authorization: str | None) -> Principal:
        key = (authorization or "").removeprefix("Bearer ").strip()
        who = self.keys.lookup(key) if key else None
        if who is None:
            raise HTTPException(401, "missing or unknown API key")
        return who

    async def upload(
        self,
        file: Annotated[UploadFile, File()],
        purpose: Annotated[str, Form()] = "batch",
        authorization: Annotated[str | None, Header()] = None,
    ):
        who = self._who(authorization)
        if purpose != "batch":
            raise InvalidRequest("purpose must be 'batch'")
        return await self.service.upload_file(
            who.department, await file.read(), file.filename or "input.jsonl"
        )

    async def content(self, file_id: str, authorization: Annotated[str | None, Header()] = None):
        who = self._who(authorization)
        return Response(
            await self.service.file_content(who.department, file_id), media_type="application/jsonl"
        )

    async def create(self, request: Request, authorization: Annotated[str | None, Header()] = None):
        who = self._who(authorization)
        body = await request.json()
        for k in ("input_file_id", "endpoint"):
            if k not in body:
                raise InvalidRequest(f"{k} is required")
        batch = await self.service.create(
            who.department, body["input_file_id"], body["endpoint"],
            body.get("completion_window", "24h"), body.get("metadata"),
        )  # fmt: skip
        return batch_json(batch)

    async def get(self, batch_id: str, authorization: Annotated[str | None, Header()] = None):
        return batch_json(await self.service.get(self._who(authorization).department, batch_id))

    async def cancel(self, batch_id: str, authorization: Annotated[str | None, Header()] = None):
        return batch_json(await self.service.cancel(self._who(authorization).department, batch_id))

    async def health(self):
        return {"ok": True}

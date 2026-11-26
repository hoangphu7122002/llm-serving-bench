"""An OpenAI-compatible engine without a model: SSE or JSON after a set TTFT and TPOT, an embedding of
fixed size. The pool behind the gateway in the Docker Compose stack (no GPU, no cost).

    python -m serve.apps.fake_engine.app --port 9000 --ttft 0.2 --tpot 0.05 --tokens 100
"""

from __future__ import annotations

import argparse
import asyncio
import json

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse


def build(ttft_s: float, tpot_s: float, tokens: int) -> FastAPI:
    app = FastAPI(title="fake engine")

    @app.get("/health")
    async def health():
        return {"ok": True}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        n = int(body.get("max_tokens") or tokens)
        if not body.get("stream"):
            await asyncio.sleep(ttft_s + n * tpot_s)
            msg = {"role": "assistant", "content": " ".join(["tok"] * n)}
            return JSONResponse({"model": body.get("model"), "choices": [{"index": 0, "message": msg}]})

        async def sse():
            await asyncio.sleep(ttft_s)
            for i in range(n):
                if i:
                    await asyncio.sleep(tpot_s)
                yield f"data: {json.dumps({'choices': [{'delta': {'content': 'tok '}}]})}\n\n".encode()
            yield b"data: [DONE]\n\n"

        return StreamingResponse(sse(), media_type="text/event-stream")

    @app.post("/v1/embeddings")
    async def embeddings(request: Request):
        body = await request.json()
        await asyncio.sleep(ttft_s)
        inputs = body["input"] if isinstance(body.get("input"), list) else [body.get("input")]
        data = [{"object": "embedding", "index": i, "embedding": [0.1] * 8} for i, _ in enumerate(inputs)]
        return {"model": body.get("model"), "data": data}

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="0.0.0.0")  # noqa: S104 (a container port)
    ap.add_argument("--port", type=int, default=9000)
    ap.add_argument("--ttft", type=float, default=0.2)
    ap.add_argument("--tpot", type=float, default=0.05)
    ap.add_argument("--tokens", type=int, default=100)
    a = ap.parse_args()
    asyncio.run(
        uvicorn.Server(uvicorn.Config(build(a.ttft, a.tpot, a.tokens), host=a.host, port=a.port)).serve()
    )


if __name__ == "__main__":
    main()

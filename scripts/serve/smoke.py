"""End-to-end check of the Docker Compose stack (`make serve-e2e`): chat, embeddings, a batch, then load that makes
Prometheus fire PoolOverload, Alertmanager call the scaler and capacity grow. Exits non-zero on the first failure.

    python scripts/serve/smoke.py          # needs: pip install httpx
"""

import asyncio
import json
import re
import sys
import time

import httpx

GW, BATCH, SCALER = "http://localhost:18080", "http://localhost:18081", "http://localhost:18090"
KEY = {"Authorization": "Bearer sk-dev-sales"}


def step(msg: str) -> None:
    print(f"- {msg}", flush=True)


def fail(msg: str):
    print(f"FAIL: {msg}", flush=True)
    sys.exit(1)


async def capacity(c: httpx.AsyncClient, pool: str) -> float:
    text = (await c.get(f"{GW}/metrics")).text
    m = re.search(rf'^pool_capacity{{pool="{pool}"}} (\S+)', text, re.M)
    return float(m.group(1)) if m else -1


async def wait_for(what: str, check, timeout_s: float, every_s: float = 2.0):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        got = await check()
        if got:
            return got
        await asyncio.sleep(every_s)
    fail(f"timeout waiting for {what} ({timeout_s:.0f} s)")


async def main() -> None:
    async with httpx.AsyncClient(timeout=120) as c:
        step("gateway, Batch API and scaler answer; the scaler gives llm-short its first slots")
        for url in (f"{GW}/health", f"{BATCH}/health", f"{SCALER}/health"):
            await wait_for(url, lambda u=url: _ok(c, u), 60)
        base = await wait_for("capacity of llm-short", lambda: _positive(c), 60)
        step(f"  capacity llm-short = {base:g}")

        step("chat (stream) through the queue")
        body = {
            "model": "qwen3-4b",
            "stream": True,
            "max_tokens": 5,
            "messages": [{"role": "user", "content": "hi"}],
        }
        r = await c.post(f"{GW}/v1/chat/completions", headers=KEY, json=body)
        if r.status_code != 200 or "[DONE]" not in r.text:
            fail(f"chat: {r.status_code} {r.text[:200]}")

        step("embeddings")
        r = await c.post(
            f"{GW}/v1/embeddings", headers=KEY, json={"model": "qwen3-embedding-0.6b", "input": "hi"}
        )
        if r.status_code != 200 or not r.json()["data"]:
            fail(f"embeddings: {r.status_code} {r.text[:200]}")

        step("batch: upload, create, wait, download")
        lines = [
            json.dumps({"custom_id": f"r{i}", "method": "POST", "url": "/v1/embeddings",
                        "body": {"model": "qwen3-embedding-0.6b", "input": f"doc {i}"}})
            for i in range(5)
        ]  # fmt: skip
        up = (
            await c.post(
                f"{BATCH}/v1/files", headers=KEY, files={"file": ("in.jsonl", "\n".join(lines).encode())}
            )
        ).json()
        b = (
            await c.post(
                f"{BATCH}/v1/batches",
                headers=KEY,
                json={"input_file_id": up["id"], "endpoint": "/v1/embeddings"},
            )
        ).json()

        async def done():
            cur = (await c.get(f"{BATCH}/v1/batches/{b['id']}", headers=KEY)).json()
            return cur if cur["status"] in ("completed", "failed", "expired", "cancelled") else None

        b = await wait_for("batch to finish", done, 90)
        if b["status"] != "completed" or b["request_counts"]["completed"] != 5:
            fail(f"batch ended {b['status']} {b['request_counts']}")
        out = (await c.get(f"{BATCH}/v1/files/{b['output_file_id']}/content", headers=KEY)).text.splitlines()
        if len(out) != 5:
            fail(f"output has {len(out)} lines")

        step("load: 30 long chats at once on a pool with 4 slots -> overload alert -> scaler adds replicas")
        load = {**body, "stream": False, "max_tokens": 120}
        tasks = [
            asyncio.create_task(c.post(f"{GW}/v1/chat/completions", headers=KEY, json=load))
            for _ in range(30)
        ]
        grown = await wait_for("capacity to grow", lambda: _grew(c, base), 100, every_s=3)
        step(f"  capacity llm-short {base:g} -> {grown:g}")
        rs = await asyncio.gather(*tasks, return_exceptions=True)
        ok = sum(1 for r in rs if not isinstance(r, Exception) and r.status_code == 200)
        step(f"  {ok}/30 chats answered 200 (the rest queued past 30 s -> 503, by design)")
        hist = (await c.get(f"{SCALER}/state")).json()["history"]
        if not any(h["signal"] == "overload" and h["applied"] for h in hist):
            fail(f"scaler never applied an overload step: {hist}")
    print("PASS", flush=True)


async def _ok(c, url):
    try:
        return (await c.get(url)).status_code == 200
    except httpx.HTTPError:
        return False


async def _positive(c):
    try:
        v = await capacity(c, "llm-short")
    except httpx.HTTPError:
        return None
    return v if v > 0 else None


async def _grew(c, base):
    v = await capacity(c, "llm-short")
    return v if v > base else None


asyncio.run(main())

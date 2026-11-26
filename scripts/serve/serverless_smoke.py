"""End-to-end check of the serverless stack (docker/compose.serve-serverless.yml): pools start at 0 replicas and there
is no waiting queue, so the first chat is refused (503 + Retry-After), the scheduled scaler sees the refusal and
starts a replica, a retry is served; then embeddings, a batch, and a burst that makes the scaler add replicas.
Exits non-zero on the first failure.

    python scripts/serve/serverless_smoke.py          # needs: pip install httpx
"""

import asyncio
import json
import re
import sys
import time

import httpx

GW, BATCH = "http://localhost:28080", "http://localhost:28081"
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


async def wait_for(what: str, check, timeout_s: float, every_s: float = 1.0):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        got = await check()
        if got:
            return got
        await asyncio.sleep(every_s)
    fail(f"timeout waiting for {what} ({timeout_s:.0f} s)")


async def main() -> None:
    body = {
        "model": "qwen3-4b",
        "stream": False,
        "max_tokens": 5,
        "messages": [{"role": "user", "content": "hi"}],
    }
    async with httpx.AsyncClient(timeout=120) as c:
        step("gateway and Batch API answer")
        for url in (f"{GW}/health", f"{BATCH}/health"):
            await wait_for(url, lambda u=url: _ok(c, u), 60)

        step("scale from zero: pool llm-short has no replica, the request is refused at once")
        r = await c.post(f"{GW}/v1/chat/completions", headers=KEY, json=body)
        if r.status_code != 503 or "retry-after" not in r.headers:
            fail(f"expected 503 + Retry-After at 0 replicas, got {r.status_code} {r.text[:200]}")

        async def served():
            r = await c.post(f"{GW}/v1/chat/completions", headers=KEY, json=body)
            return r if r.status_code == 200 else None

        step("  the scheduled scaler sees the refusal, starts a replica; a retry is served")
        await wait_for("a served chat after the cold start", served, 90)
        base = await capacity(c, "llm-short")
        step(f"  capacity llm-short = {base:g}")

        step("embeddings")
        r = await c.post(
            f"{GW}/v1/embeddings", headers=KEY, json={"model": "qwen3-embedding-0.6b", "input": "hi"}
        )
        if r.status_code == 503:  # the embed pool is at 0 too: the same cold start
            r = await wait_for("embeddings after the cold start", lambda: _embed(c), 90)
        if r.status_code != 200 or not r.json()["data"]:
            fail(f"embeddings: {r.status_code} {r.text[:200]}")

        step("batch: upload, create, wait (the worker retries what the pool refuses), download")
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

        b = await wait_for("batch to finish", done, 120)
        if b["status"] != "completed" or b["request_counts"]["completed"] != 5:
            fail(f"batch ended {b['status']} {b['request_counts']}")
        out = (await c.get(f"{BATCH}/v1/files/{b['output_file_id']}/content", headers=KEY)).text.splitlines()
        if len(out) != 5:
            fail(f"output has {len(out)} lines")

        step("burst: 30 chats at once on a pool with few slots -> refusals -> the scaler adds replicas")
        load = {**body, "max_tokens": 120}
        tasks = [
            asyncio.create_task(c.post(f"{GW}/v1/chat/completions", headers=KEY, json=load))
            for _ in range(30)
        ]
        grown = await wait_for("capacity to grow", lambda: _grew(c, base), 60, every_s=2)
        step(f"  capacity llm-short {base:g} -> {grown:g}")
        rs = await asyncio.gather(*tasks, return_exceptions=True)
        codes = [r.status_code for r in rs if not isinstance(r, Exception)]
        step(
            f"  answers: {codes.count(200)} x 200, {codes.count(503)} x 503 (no queue: the rest is refused, by design)"
        )
        if any(code not in (200, 503) for code in codes):
            fail(f"unexpected status in the burst: {sorted(set(codes))}")
    print("PASS", flush=True)


async def _ok(c, url):
    try:
        return (await c.get(url)).status_code == 200
    except httpx.HTTPError:
        return False


async def _embed(c):
    r = await c.post(
        f"{GW}/v1/embeddings", headers=KEY, json={"model": "qwen3-embedding-0.6b", "input": "hi"}
    )
    return r if r.status_code == 200 else None


async def _grew(c, base):
    v = await capacity(c, "llm-short")
    return v if v > base else None


asyncio.run(main())

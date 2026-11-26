"""Failure checks on the serverless stack (docker/compose.serve-serverless.yml), the same five as scripts/serve/chaos.py on the
Redis stack. Each check says PASS or FAIL; the exit code is the number of failures.

  1 scale to zero    after a load, an idle pool gives every replica back (capacity 0)
  2 gateway restart  capacity in DynamoDB survives a restarting gateway (not reset), the next chat is served at once
  3 worker killed    a batch still completes when the worker dies mid-batch (SQS delivers the task again)
  4 engine down      tasks retry, land in the DLQ after the last attempt, the batch ends with them counted failed
  5 stuck batch      a batch left in FINALIZING (a worker died writing files) is completed by the sweeper

    python scripts/serve/serverless_chaos.py                # the stack must be up (see docker/compose.serve-serverless.yml)
    python scripts/serve/serverless_chaos.py stuck_batch    # only the named checks
"""

import asyncio
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import boto3
import httpx

GW, BATCH = "http://localhost:28080", "http://localhost:28081"
KEY = {"Authorization": "Bearer sk-dev-sales"}
COMPOSE_FILE = Path(__file__).resolve().parents[2] / "docker" / "compose.serve-serverless.yml"
COMPOSE = ["docker", "compose", "-p", "endpoint-sls", "-f", str(COMPOSE_FILE)]
results: list[tuple[str, bool, str]] = []


def dc(*args: str) -> None:
    subprocess.run([*COMPOSE, *args], check=True, capture_output=True)


async def capacity(c, pool="llm-short") -> float:
    m = re.search(rf'^pool_capacity{{pool="{pool}"}} (\S+)', (await c.get(f"{GW}/metrics")).text, re.M)
    return float(m.group(1)) if m else -1


async def wait_for(check, timeout_s, every_s=3.0):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        got = await check()
        if got:
            return got
        await asyncio.sleep(every_s)
    return None


async def submit(c, n, model="qwen3-4b", path="/v1/chat/completions", tokens=40):
    body = {"model": model, "max_tokens": tokens, "messages": [{"role": "user", "content": "hi"}]}
    if path == "/v1/embeddings":
        body = {"model": model, "input": "x"}
    lines = [
        json.dumps({"custom_id": f"r{i}", "method": "POST", "url": path, "body": body}) for i in range(n)
    ]
    up = (
        await c.post(
            f"{BATCH}/v1/files", headers=KEY, files={"file": ("in.jsonl", "\n".join(lines).encode())}
        )
    ).json()
    return (
        await c.post(f"{BATCH}/v1/batches", headers=KEY, json={"input_file_id": up["id"], "endpoint": path})
    ).json()


async def finished(c, batch_id, timeout_s):
    async def done():
        cur = (await c.get(f"{BATCH}/v1/batches/{batch_id}", headers=KEY)).json()
        return cur if cur["status"] in ("completed", "failed", "expired", "cancelled") else None

    return await wait_for(done, timeout_s)


def record(name, ok, detail):
    results.append((name, ok, detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}", flush=True)


async def served(c, tokens=5):
    """One chat that is answered 200, retrying the refusals of a pool that is still starting."""
    body = {"model": "qwen3-4b", "max_tokens": tokens, "messages": [{"role": "user", "content": "hi"}]}

    async def one():
        r = await c.post(f"{GW}/v1/chat/completions", headers=KEY, json=body)
        return r if r.status_code == 200 else None

    return await wait_for(one, 90, every_s=1)


async def scale_down(c):
    await served(c)
    load = {"model": "qwen3-4b", "max_tokens": 120, "messages": [{"role": "user", "content": "hi"}]}
    tasks = [
        asyncio.create_task(c.post(f"{GW}/v1/chat/completions", headers=KEY, json=load)) for _ in range(30)
    ]
    await asyncio.gather(*tasks, return_exceptions=True)
    peak = await capacity(c)
    zero = await wait_for(lambda: _at_zero(c), 900, every_s=5)
    record(
        "scale to zero",
        bool(peak > 0 and zero),
        f"capacity {peak:g} after a burst -> {zero} (one step per 60 s: down_quiet_s and the down cooldown)",
    )


async def _gt(c, v):
    x = await capacity(c)
    return x if x > v else None


async def _at_zero(c):
    return "0" if await capacity(c) == 0 else None  # a bare 0 would read as 'not yet'


async def gateway_restart(c):
    await served(c)
    before = await capacity(c)
    dc("restart", "gateway")
    ok = await wait_for(lambda: _up(c), 60, every_s=2)
    after = await capacity(c) if ok else None
    first = await c.post(
        f"{GW}/v1/chat/completions",
        headers=KEY,
        json={"model": "qwen3-4b", "max_tokens": 5, "messages": [{"role": "user", "content": "hi"}]},
    )
    record(
        "gateway restart",
        before > 0 and (after or 0) > 0 and first.status_code == 200,
        f"capacity {before:g} before, {after} after (the scaler may move it), first chat after: {first.status_code}",
    )


async def _up(c):
    try:
        return (await c.get(f"{GW}/health")).status_code == 200
    except httpx.HTTPError:
        return False


async def worker_killed(c):
    b = await submit(c, 12, tokens=60)  # ~3 s each, 4 at a time
    await asyncio.sleep(4)
    dc("kill", "batch-worker")
    await asyncio.sleep(2)
    dc("up", "-d", "batch-worker")
    done = await finished(c, b["id"], 120)
    counts = done and done["request_counts"]
    record(
        "worker killed",
        bool(done and done["status"] == "completed" and counts["completed"] == 12),
        f"{done and done['status']} {counts}",
    )


async def engine_down(c):
    sqs = boto3.client("sqs", endpoint_url="http://localhost:24566", region_name="us-east-1",
                       aws_access_key_id="test", aws_secret_access_key="test")  # fmt: skip
    dc("stop", "fake-engine")
    try:
        b = await submit(c, 2, model="qwen3-embedding-0.6b", path="/v1/embeddings")
        done = await finished(c, b["id"], 200)
    finally:
        dc("start", "fake-engine")
    url = sqs.get_queue_url(QueueName="batch-tasks-dlq")["QueueUrl"]
    depth = int(
        sqs.get_queue_attributes(QueueUrl=url, AttributeNames=["ApproximateNumberOfMessages"])["Attributes"][
            "ApproximateNumberOfMessages"
        ]
    )
    ok = bool(done and done["status"] == "completed" and done["request_counts"]["failed"] == 2 and depth >= 2)
    record(
        "engine down", ok, f"{done and done['status']} {done and done['request_counts']}, DLQ depth {depth}"
    )


async def stuck_batch(c):
    b = await submit(c, 3, model="qwen3-embedding-0.6b", path="/v1/embeddings")
    done = await finished(c, b["id"], 120)
    table = boto3.resource("dynamodb", endpoint_url="http://localhost:28000", region_name="us-east-1",
                           aws_access_key_id="test", aws_secret_access_key="test").Table("llmep-batches")  # fmt: skip
    table.update_item(  # the batch state, as a worker that died would leave it
        Key={"pk": f"batch#{b['id']}"},
        UpdateExpression="SET #s = :f, output_file_id = :o, updated_at = :t, active = :a",
        ExpressionAttributeNames={"#s": "status"},
        ExpressionAttributeValues={":f": "finalizing", ":o": "", ":t": int(time.time()) - 3600, ":a": "1"},
    )
    again = await finished(c, b["id"], 90)
    ok = bool(done and again and again["status"] == "completed" and again["output_file_id"])
    record(
        "stuck batch",
        ok,
        f"forced back to finalizing, sweeper -> {again and again['status']}, output {again and again['output_file_id']}",
    )


async def main():
    async with httpx.AsyncClient(timeout=120) as c:
        if not await wait_for(lambda: _up(c), 60, every_s=2):
            sys.exit("the stack is not up: see docker/compose.serve-serverless.yml")
        checks = {
            f.__name__: f for f in (scale_down, gateway_restart, worker_killed, engine_down, stuck_batch)
        }
        for check in [checks[n] for n in sys.argv[1:]] or checks.values():
            try:
                await check(c)
            except Exception as e:  # a check that crashes is a failure, the others still run
                record(check.__name__, False, f"{type(e).__name__}: {e}")
    bad = sum(1 for _, ok, _ in results if not ok)
    print(f"{len(results) - bad}/{len(results)} passed", flush=True)
    sys.exit(bad)


asyncio.run(main())

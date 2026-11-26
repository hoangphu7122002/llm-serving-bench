"""Closed-loop load test of one OpenAI-compatible server (llama-server, SGLang, ...). It starts nothing itself.

For each concurrency level C it runs N streaming chats with C in flight at all times and prints TTFT p50/p95, the
aggregate output tok/s (all output chunks / wall time of the level), the per-request tok/s (decode rate after the
first token) and the error count. One output chunk is counted as one token (both servers send one token per chunk).

    python scripts/serve/local_bench.py --base-url http://localhost:8099 --model qwen3-4b --concurrency 1,2,4,8
"""

import argparse
import asyncio
import json
import statistics
import time

import httpx

WORDS = (
    "A delivery platform keeps a log of every order: the customer, the restaurant, the items, the price, the courier "
    "and the minutes each step took. Explain in plain words how a small team could read such a log to find slow "
    "restaurants, late couriers and items that are often out of stock, and what first three charts they should draw. "
)


def make_prompt(i: int) -> str:
    """About 200 tokens; a per-request prefix keeps the server's prompt cache from hiding the prefill."""
    return f"Request {i}-{time.time_ns()}. " + WORDS * 3 + "Answer in about 300 words."


async def one(c: httpx.AsyncClient, args: argparse.Namespace, i: int) -> dict:
    body = {
        "model": args.model,
        "stream": True,
        "max_tokens": args.max_tokens,
        "temperature": 0.7,
        "messages": [{"role": "user", "content": make_prompt(i)}],
    }
    t0, first, n = time.perf_counter(), None, 0
    try:
        async with c.stream("POST", f"{args.base_url}/v1/chat/completions", json=body) as r:
            if r.status_code != 200:
                return {"ok": False, "err": f"http {r.status_code}"}
            async for line in r.aiter_lines():
                if not line.startswith("data:") or line.strip() == "data: [DONE]":
                    continue
                delta = (json.loads(line[5:]).get("choices") or [{}])[0].get("delta", {})
                if delta.get("content") or delta.get("reasoning_content"):
                    n += 1
                    first = first or time.perf_counter()
    except (httpx.HTTPError, json.JSONDecodeError) as e:
        return {"ok": False, "err": type(e).__name__}
    end = time.perf_counter()
    if first is None or n == 0:
        return {"ok": False, "err": "no tokens"}
    return {"ok": True, "ttft": first - t0, "tokens": n, "tps": (n - 1) / (end - first) if n > 1 else 0.0}


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else float("nan")


async def level(c: httpx.AsyncClient, args: argparse.Namespace, conc: int) -> None:
    todo = iter(range(args.requests))
    out: list[dict] = []

    async def worker() -> None:
        for i in todo:
            out.append(await one(c, args, i))

    t0 = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(conc)))
    wall = time.perf_counter() - t0
    ok = [r for r in out if r["ok"]]
    ttft = [r["ttft"] for r in ok]
    total = sum(r["tokens"] for r in ok)
    per_req = statistics.mean(r["tps"] for r in ok) if ok else float("nan")
    print(
        f"C={conc:<3} n={len(out):<3} TTFT p50={pct(ttft, 0.5):6.2f}s p95={pct(ttft, 0.95):6.2f}s  "
        f"agg={total / wall:7.1f} tok/s  per-req={per_req:6.1f} tok/s  errors={len(out) - len(ok)}  wall={wall:.0f}s",
        flush=True,
    )


async def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--concurrency", default="1,2,4,8", help="comma list")
    p.add_argument("--requests", type=int, default=16, help="requests per level")
    p.add_argument("--max-tokens", type=int, default=256)
    args = p.parse_args()
    async with httpx.AsyncClient(timeout=httpx.Timeout(600.0)) as c:
        await one(c, args, -1)  # warm-up, not counted
        for conc in (int(x) for x in args.concurrency.split(",")):
            await level(c, args, conc)


if __name__ == "__main__":
    asyncio.run(main())

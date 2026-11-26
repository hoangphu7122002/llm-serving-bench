"""Real-pool checks of the scaler and the gateway (cases A-H of CHANGELOG Step 132). Each case says PASS or FAIL;
the exit code is the number of failures. The gateway side runs on the laptop; only the pool is on a platform.

  A cold start        pool at 0: the first chat waits in the gateway (cold_start_timeout_s) and is 200, no 503
  B overload 1->2     load above one replica's slots: capacity grows to two replicas, most chats are 200
  C burst 1->4        load above four replicas' slots: capacity reaches four replicas and never passes the ceiling
  D idle ->0          idle pool: capacity returns to the floor, slots leave before replicas (invariant below)
  E warm schedule     inside a warm window: capacity is there before any request, a chat is 200 at once
  F container killed  (modal) one container stopped: ready drops, capacity follows, new chats still 200
  G gateway restart   capacity written by the scaler survives a restarting gateway
  H batch + chat      a batch of 200 completes while interactive chats keep getting 200
  I scaler dies       2 replicas up, the scaler stalls then is killed: replicas and chats go on (run D after it)

While a case runs, a sampler checks one invariant on the platform (modal): capacity <= ready replicas x slots.

    python scripts/serve/modal_check.py --target fake --slots 4              # the Compose stack (make serve-stack): logic only
    python scripts/serve/modal_check.py --target modal --slots 32 A B D F    # the named cases, on the real pool
"""

import argparse
import asyncio
import json
import os
import re
import statistics
import subprocess
import time

import httpx

# Laptop stack by default. For the AWS stack: LLMEP_GW / LLMEP_BATCH = the two Function URLs, LLMEP_API_KEY = a
# gateway key, LLMEP_ADMISSION_TABLE = the DynamoDB admission table (capacity is read from its pool item).
GW = os.environ.get("LLMEP_GW", "http://localhost:18080").rstrip("/")
BATCH = os.environ.get("LLMEP_BATCH", "http://localhost:18081").rstrip("/")
SCALER = "http://localhost:18090"
KEY = {"Authorization": f"Bearer {os.environ.get('LLMEP_API_KEY', 'sk-dev-sales')}"}
ADMISSION_TABLE = os.environ.get("LLMEP_ADMISSION_TABLE")
POOL, MODEL = "llm-short", "qwen3-4b"
results: list[tuple[str, bool, str]] = []
violations: list[str] = []
LAG_GRACE = 2  # samples capacity may stay above ready x slots: the scaler writes capacity once per tick
max_lag = 0  # the longest such run seen, reported as a number


def modal_containers(app: str) -> list[str]:
    out = subprocess.run(["modal", "container", "list", "--json"], capture_output=True, text=True, check=True)  # noqa: S607
    return [x["container_id"] for x in json.loads(out.stdout) if x["app_name"] == app]


class Ctx:
    def __init__(self, c: httpx.AsyncClient, args: argparse.Namespace):
        self.c, self.slots, self.target = c, args.slots, args.target
        self.app, self.fn = args.modal_app, "serve"
        self.restart_cmd = args.restart_cmd

    async def capacity(self) -> float:
        if ADMISSION_TABLE:  # the AWS gateway has many copies: the admission item is the one truth
            return await asyncio.to_thread(self._table_capacity)
        for attempt in range(3):  # a keep-alive connection the gateway just closed: ask again
            try:
                text = (await self.c.get(f"{GW}/metrics")).text
                break
            except httpx.TransportError:
                if attempt == 2:
                    raise
                await asyncio.sleep(1)
        m = re.search(rf'^pool_capacity{{pool="{POOL}"}} (\S+)', text, re.M)
        return float(m.group(1)) if m else -1

    @staticmethod
    def _table_capacity() -> float:
        import boto3  # noqa: PLC0415

        item = (
            boto3.resource("dynamodb")
            .Table(ADMISSION_TABLE)
            .get_item(Key={"pk": f"pool#{POOL}"}, ConsistentRead=True)
            .get("Item")
        )
        return float(item["capacity"]) if item else -1

    def ready(self) -> int | None:
        """Containers the platform reports (modal only; it may include one still starting)."""
        if self.target != "modal":
            return None
        return len(modal_containers(self.app))  # a Server has no Function stats (ConflictError)

    async def chat(self, tokens: int = 64, timeout: float = 120) -> int:
        body = {
            "model": MODEL,
            "max_tokens": tokens,
            "messages": [{"role": "user", "content": "Count to ten."}],
        }
        try:
            return (
                await self.c.post(f"{GW}/v1/chat/completions", headers=KEY, json=body, timeout=timeout)
            ).status_code
        except httpx.HTTPError:
            return 0

    async def load(self, n: int, tokens: int = 128) -> list[int]:
        return list(await asyncio.gather(*(self.chat(tokens) for _ in range(n))))


async def sustain(ctx: Ctx, n: int, target: float, timeout_s: float) -> tuple[float, list[int]]:
    """n workers that keep chatting until capacity reaches target: a steady load, because the overload alert
    needs it to last (waves that end together let in-flight dip under the threshold and reset the alert)."""
    codes: list[int] = []
    done = asyncio.Event()

    async def worker():
        while not done.is_set():
            code = await ctx.chat(128)
            codes.append(code)
            if code in (429, 503):  # honour Retry-After: a tight loop on 429 only floods the gateway
                await asyncio.sleep(2)

    workers = [asyncio.create_task(worker()) for _ in range(n)]
    t0 = time.time()
    cap = await ctx.capacity()
    while cap < target and time.time() - t0 < timeout_s:
        await asyncio.sleep(5)
        cap = await ctx.capacity()
    done.set()
    await asyncio.gather(*workers)
    return cap, codes


async def wait_for(check, timeout_s: float, every_s: float = 5.0):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        got = await check()
        if got:
            return got
        await asyncio.sleep(every_s)
    return None


async def sampler(ctx: Ctx, stop: asyncio.Event, series: list[tuple[float, float, int | None]]):
    """capacity and ready every 5 s; capacity above ready x slots is a promise the platform cannot keep."""
    global max_lag  # noqa: PLW0603
    run = 0
    while not stop.is_set():
        cap, ready = await ctx.capacity(), await asyncio.to_thread(ctx.ready)
        series.append((time.time(), cap, ready))
        if ready is not None and cap > ready * ctx.slots:
            run += 1
            max_lag = max(max_lag, run)
            if (
                run > LAG_GRACE
            ):  # a short lag after a replica leaves is the tick delay; a longer one is a break
                violations.append(f"capacity {cap:g} > ready {ready} x slots {ctx.slots} for {run} samples")
        else:
            run = 0
        await asyncio.sleep(5)


def record(name: str, ok: bool, detail: str):
    results.append((name, ok, detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}", flush=True)


def ok_rate(codes: list[int]) -> float:
    return sum(1 for s in codes if s == 200) / max(len(codes), 1)


async def grew_to(ctx: Ctx, at_least: float, timeout_s: float):
    async def check():
        cap = await ctx.capacity()
        return cap if cap >= at_least else None

    return await wait_for(check, timeout_s)


async def cold_start(ctx: Ctx):
    if ctx.target != "modal":
        return record("A cold start", True, "skipped (the fake pool never sits at 0)")

    async def at_zero():  # A starts from no container; one from an earlier case may still be in its scaledown
        return await asyncio.to_thread(ctx.ready) == 0

    await wait_for(at_zero, 5 * 60, every_s=10)
    t0 = time.time()
    first = await ctx.chat(
        timeout=150
    )  # the gateway holds the request (cold_start_timeout_s) until a replica is up
    waited = time.time() - t0
    record(
        "A cold start",
        first == 200 and waited < 120,
        f"first chat {first} after {waited:.0f} s, no 503 in between",
    )


async def warm_one(ctx: Ctx):
    """B starts from one replica, not from a pool at 0: chat until the scaler has one up (modal only)."""
    if ctx.target == "modal" and await ctx.capacity() < ctx.slots:

        async def answered():
            return await ctx.chat(tokens=8, timeout=60) == 200

        await wait_for(answered, 15 * 60, every_s=10)


async def overload_one_to_two(ctx: Ctx):
    await warm_one(ctx)
    cap0 = await ctx.capacity()
    got, codes = await sustain(ctx, int(ctx.slots * 1.5), cap0 + ctx.slots, 10 * 60)
    record(
        "B overload 1->2",
        got >= cap0 + ctx.slots and ok_rate(codes) >= 0.8,
        f"capacity {cap0:g} -> {got:g} (one more replica = +{ctx.slots}), 200s {ok_rate(codes):.0%} of {len(codes)}",
    )


async def burst_one_to_four(ctx: Ctx):
    peak: list[float] = []

    async def watch():
        for _ in range(120):
            peak.append(await ctx.capacity())
            await asyncio.sleep(5)

    w = asyncio.create_task(watch())
    got, codes = await sustain(ctx, ctx.slots * 5, 4 * ctx.slots, 25 * 60)  # one alert step per ~2-3 min
    w.cancel()
    record("C burst 1->4", got >= 4 * ctx.slots and max(peak, default=0) <= 4 * ctx.slots,
           f"capacity peak {max(peak, default=0):g} (ceiling {4 * ctx.slots}), 200s {ok_rate(codes):.0%}")  # fmt: skip


async def idle_to_floor(ctx: Ctx):
    async def at_floor():
        cap = await ctx.capacity()
        return cap <= ctx.slots * (0 if ctx.target == "modal" else 1)

    got = await wait_for(at_floor, 25 * 60, every_s=15)
    record(
        "D idle -> floor",
        bool(got) and not violations,
        f"capacity {await ctx.capacity():g}; invariant breaks: {violations[:3]}; longest lag {max_lag} samples",
    )


async def warm_schedule(ctx: Ctx):
    cap = await ctx.capacity()
    t0 = time.time()
    code = await ctx.chat(tokens=16, timeout=20)
    record(
        "E warm schedule",
        cap >= ctx.slots and code == 200,
        f"capacity {cap:g} before any request, chat {code} in {time.time() - t0:.1f} s",
    )


async def container_killed(ctx: Ctx):
    if ctx.target != "modal":
        return record("F container killed", True, "skipped (needs a real platform)")
    ids = modal_containers(ctx.app)
    if len(ids) < 2:
        return record("F container killed", False, f"need >= 2 containers, found {len(ids)} (run B first)")
    before = ctx.ready()
    subprocess.run(["modal", "container", "stop", "-y", ids[0]], check=True)  # noqa: S603, S607

    async def dropped():
        r = await asyncio.to_thread(ctx.ready)
        return r is not None and r < (before or 0)

    saw_drop = await wait_for(dropped, 120, every_s=3)
    codes = await ctx.load(ctx.slots // 2, tokens=32)
    record("F container killed", bool(saw_drop) and ok_rate(codes) >= 0.8 and not violations,
           f"ready {before} -> {await asyncio.to_thread(ctx.ready)}, chats 200 {ok_rate(codes):.0%}, breaks {violations[:2]}")  # fmt: skip


async def scaler_dies(ctx: Ctx):
    """2 replicas up, the scaler is stalled 45 s, then killed (modal_stack restarts it): replicas and chats go on."""
    if ctx.target != "modal":
        return record("I scaler dies", True, "skipped (needs a real pool)")
    await warm_one(ctx)
    cap0 = await ctx.capacity()
    await sustain(ctx, int(ctx.slots * 1.5), cap0 + ctx.slots, 10 * 60)
    before = await asyncio.to_thread(ctx.ready)
    subprocess.run(["pkill", "-STOP", "-f", "serve.apps.scaler.entrypoint"], check=True)  # noqa: S607
    await asyncio.sleep(45)
    stalled = ok_rate(await ctx.load(ctx.slots // 2, tokens=32))
    subprocess.run(["pkill", "-CONT", "-f", "serve.apps.scaler.entrypoint"], check=True)  # noqa: S607
    subprocess.run(["pkill", "-9", "-f", "serve.apps.scaler.entrypoint"], check=True)  # noqa: S607
    await asyncio.sleep(20)
    killed = ok_rate(await ctx.load(ctx.slots // 2, tokens=32))
    after, cap = await asyncio.to_thread(ctx.ready), await ctx.capacity()
    record(
        "I scaler dies",
        (before or 0) >= 2 and stalled >= 0.8 and killed >= 0.8 and cap > 0 and not violations,
        f"ready {before} -> {after}, 200s while stalled {stalled:.0%}, after kill {killed:.0%}, capacity {cap:g}, breaks {violations[:2]}",
    )


async def gateway_restart(ctx: Ctx):
    before = await ctx.capacity()
    subprocess.run(ctx.restart_cmd, shell=True, check=True, capture_output=True)  # noqa: S602 (operator's own command)

    async def up():
        try:
            return (await ctx.c.get(f"{GW}/health")).status_code == 200
        except httpx.HTTPError:
            return False

    await wait_for(up, 90, every_s=2)
    after = await ctx.capacity()
    record(
        "G gateway restart", before > 0 and after == before, f"capacity {before:g} before, {after:g} after"
    )


async def batch_and_chat(ctx: Ctx):
    n = 200
    body = {"model": MODEL, "max_tokens": 32, "messages": [{"role": "user", "content": "hi"}]}
    lines = [
        json.dumps({"custom_id": f"r{i}", "method": "POST", "url": "/v1/chat/completions", "body": body})
        for i in range(n)
    ]
    up = (
        await ctx.c.post(
            f"{BATCH}/v1/files", headers=KEY, files={"file": ("in.jsonl", "\n".join(lines).encode())}
        )
    ).json()
    b = (
        await ctx.c.post(
            f"{BATCH}/v1/batches",
            headers=KEY,
            json={"input_file_id": up["id"], "endpoint": "/v1/chat/completions"},
        )
    ).json()
    probes: list[int] = []
    t0 = time.time()
    while time.time() - t0 < 30 * 60:
        cur = (await ctx.c.get(f"{BATCH}/v1/batches/{b['id']}", headers=KEY)).json()
        if cur["status"] in ("completed", "failed", "expired", "cancelled"):
            break
        probes.append(await ctx.chat(tokens=16, timeout=40))
        await asyncio.sleep(5)
    counts = cur["request_counts"]
    record("H batch + chat", cur["status"] == "completed" and counts["completed"] == n and ok_rate(probes) >= 0.9,
           f"{cur['status']} {counts} in {time.time() - t0:.0f} s, interactive 200s {ok_rate(probes):.0%} of {len(probes)}")  # fmt: skip


CASES = {"A": cold_start, "B": overload_one_to_two, "C": burst_one_to_four, "D": idle_to_floor,
         "E": warm_schedule, "F": container_killed, "G": gateway_restart, "H": batch_and_chat,
         "I": scaler_dies}  # fmt: skip


async def main(args: argparse.Namespace):
    async with httpx.AsyncClient(timeout=120) as c:
        ctx = Ctx(c, args)
        stop, series = asyncio.Event(), []
        sample = asyncio.create_task(sampler(ctx, stop, series))
        for name in args.cases or CASES:
            try:
                await CASES[name](ctx)
            except Exception as e:  # a case that crashes is a failure, the others still run
                record(name, False, f"{type(e).__name__}: {e}")
        stop.set()
        await sample
    caps = [s[1] for s in series]
    if caps:
        print(
            f"samples {len(caps)}, capacity min {min(caps):g} median {statistics.median(caps):g} max {max(caps):g}"
        )
    bad = sum(1 for _, ok, _ in results if not ok)
    print(f"{len(results) - bad}/{len(results)} passed", flush=True)
    raise SystemExit(bad)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cases", nargs="*", metavar="CASE", help="letters A-H; none = all")
    ap.add_argument("--target", choices=["fake", "modal"], required=True)
    ap.add_argument("--slots", type=int, required=True, help="slots per replica = max_inflight_per_replica")
    ap.add_argument("--modal-app", default="llmep-llm-short")
    ap.add_argument(
        "--restart-cmd", default="docker compose -f docker/compose.serve.yml --profile stack restart gateway"
    )
    parsed = ap.parse_args()
    if unknown := [x for x in parsed.cases if x not in CASES]:
        ap.error(f"unknown case {unknown}; choose from {list(CASES)}")
    asyncio.run(main(parsed))

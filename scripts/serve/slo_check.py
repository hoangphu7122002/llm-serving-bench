"""How many simulated users does a pool hold at each SLO tier, measured THROUGH the gateway.

Closed loop: U users; each sends one STREAMING chat, reads it to the end, thinks Z seconds, repeats. The first
--warmup-s seconds are not counted; the next --duration-s are (a request counts by its start time). Per U we print
n / failed, TTFT and TPOT p50/p95, attainment per tier (share of ALL counted requests; a failure is a miss), pass
flags (>= 0.90), client-side peak concurrency, the gateway's max pool_in_flight / pool_capacity (GET /metrics, every
5 s), 429/503 counts, and a Little's-law cross-check: mean concurrent requests vs U x R/(R+Z).

TTFT = time to the first content chunk. TPOT = (t_last - t_first) / (content_chunks - 1); a one-chunk answer has
no TPOT and is judged on TTFT alone (same rule as core/slo/tier.py, which this script imports).

Workload: lengths come from the fitted spec (configs/workloads/assistant-mix.yaml): per request pick a class by
`share`, draw in_tok / out_tok from a lognormal fitted to {median, p90} clipped to max. Prompts are FILLER
(a repeated word, about one token each), not real text; max_tokens = out_tok capped by --max-out-tok. in_tok is
capped by --max-in-tok. Think time is EXPONENTIAL with mean --think-s (a memoryless gap; --think-fixed makes it
constant). Seeded (--seed) so two runs ask the same lengths.

    python scripts/serve/slo_check.py --users 4,8,16,32,64 --out /tmp/slo.md
    python scripts/serve/slo_check.py http://localhost:18080 --users 8 --duration-s 60 --think-s 10
"""

import argparse
import asyncio
import json
import math
import random
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from serve.core.slo.tier import PASS_RATIO, TIERS  # noqa: E402

SPEC = Path(__file__).resolve().parents[2] / "configs" / "workloads" / "assistant-mix.yaml"
Z90 = 1.2815515655446004  # standard normal 90th percentile


@dataclass
class Sample:
    start: float
    status: int  # 0 = transport error, timeout or an empty 200
    ttft: float | None = None
    tpot: float | None = None
    end: float = 0.0


# ---------- maths ----------


def percentile(xs: list[float], q: float) -> float | None:
    """Linear interpolation between order statistics; None for no data."""
    if not xs:
        return None
    s = sorted(xs)
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def attainment(samples: list[Sample]) -> dict[str, float]:
    """Share of ALL samples meeting each tier. A failed request (status != 200) is a miss."""
    n = len(samples)
    out = {}
    for name, tier in TIERS.items():
        ok = sum(1 for s in samples if s.status == 200 and tier.met_by(s.ttft, s.tpot))
        out[name] = ok / n if n else 0.0
    return out


def lognormal_tokens(rng: random.Random, spec: dict, cap: int) -> int:
    median, p90 = spec["median"], spec["p90"]
    sigma = math.log(p90 / median) / Z90 if p90 > median else 0.0
    x = median * math.exp(sigma * rng.gauss(0, 1))
    return max(1, min(int(round(x)), spec.get("max", cap), cap))


class Workload:
    def __init__(self, spec_path: Path, seed: int, max_in: int, max_out: int):
        spec = yaml.safe_load(spec_path.read_text())
        self.classes = [c for c in spec["classes"].values() if c["share"] > 0]
        self.rng, self.max_in, self.max_out = random.Random(seed), max_in, max_out

    def draw(self) -> tuple[int, int]:
        cls = self.rng.choices(self.classes, [c["share"] for c in self.classes])[0]
        return (
            lognormal_tokens(self.rng, cls["first_tok"], self.max_in),
            lognormal_tokens(self.rng, cls["out_tok"], self.max_out),
        )


# ---------- the closed loop ----------


@dataclass
class Level:
    users: int
    samples: list[Sample] = field(default_factory=list)
    peak_inflight: int = 0
    mean_inflight: float = 0.0
    gw_in_flight: float = 0.0
    gw_capacity: float = 0.0


class Gauge:
    """Client-side in-flight count, integrated over [t0, t1] for the Little's-law mean."""

    def __init__(self, t0: float, t1: float):
        self.t0, self.t1, self.n, self.last, self.area, self.peak = t0, t1, 0, t0, 0.0, 0

    def _tick(self, now: float) -> None:
        a, b = max(self.last, self.t0), min(now, self.t1)
        if b > a:
            self.area += self.n * (b - a)
        self.last = max(self.last, now)

    def add(self, d: int, now: float) -> None:
        self._tick(now)
        self.n += d
        self.peak = max(self.peak, self.n)

    def mean(self) -> float:
        self._tick(self.t1)
        return self.area / (self.t1 - self.t0)


async def one_chat(
    c: httpx.AsyncClient, url: str, headers: dict, model: str, in_tok: int, out_tok: int, timeout: float
) -> Sample:
    body = {
        "model": model,
        "stream": True,
        "max_tokens": out_tok,
        "messages": [{"role": "user", "content": " ".join(["hello"] * in_tok)}],
    }
    s = Sample(start=time.monotonic(), status=0)
    t_first = t_last = 0.0
    chunks = 0
    try:
        async with asyncio.timeout(timeout):
            async with c.stream("POST", f"{url}/v1/chat/completions", headers=headers, json=body) as r:
                s.status = r.status_code
                if r.status_code == 200:
                    async for line in r.aiter_lines():
                        if not line.startswith("data:") or line.strip() == "data: [DONE]":
                            continue
                        try:
                            ch = json.loads(line[5:])["choices"][0]
                        except (ValueError, KeyError, IndexError):
                            continue
                        if (ch.get("delta") or {}).get("content"):
                            now = time.monotonic()
                            if chunks == 0:
                                t_first = now
                            t_last, chunks = now, chunks + 1
    except (httpx.HTTPError, TimeoutError):
        s.status = 0
    s.end = time.monotonic()
    if s.status == 200 and chunks == 0:
        s.status = 0  # a 200 with no content is a failure for the user
    if chunks:
        s.ttft = t_first - s.start
        s.tpot = (t_last - t_first) / (chunks - 1) if chunks > 1 else None
    return s


async def user_loop(
    c: httpx.AsyncClient,
    args: argparse.Namespace,
    wl: Workload,
    rng: random.Random,
    t_count: float,
    t_stop: float,
    gauge: Gauge,
    level: Level,
) -> None:
    headers = {"Authorization": f"Bearer {args.key}"}
    await asyncio.sleep(rng.uniform(0, args.think_s))  # spread the first requests
    while time.monotonic() < t_stop:
        in_tok, out_tok = wl.draw()
        gauge.add(1, time.monotonic())
        s = await one_chat(c, args.url, headers, args.model, in_tok, out_tok, args.timeout_s)
        gauge.add(-1, time.monotonic())
        if s.start >= t_count:
            level.samples.append(s)
        z = args.think_s if args.think_fixed else rng.expovariate(1 / args.think_s)
        await asyncio.sleep(z)


async def sample_metrics(
    c: httpx.AsyncClient, url: str, pool: str | None, level: Level, every: float
) -> None:
    label = re.escape(pool) if pool else '[^"]*'
    while True:
        try:
            text = (await c.get(f"{url}/metrics", timeout=5)).text
            for name, attr in (("pool_in_flight", "gw_in_flight"), ("pool_capacity", "gw_capacity")):
                for m in re.finditer(rf'^{name}{{pool="{label}"}} (\S+)', text, re.M):
                    setattr(level, attr, max(getattr(level, attr), float(m.group(1))))
        except (httpx.HTTPError, ValueError):
            pass
        await asyncio.sleep(every)


async def run_level(c: httpx.AsyncClient, args: argparse.Namespace, users: int, wl: Workload) -> dict:
    level = Level(users)
    t_start = time.monotonic()
    t_count, t_stop = t_start + args.warmup_s, t_start + args.warmup_s + args.duration_s
    gauge = Gauge(t_count, t_stop)
    rng = random.Random(args.seed + users)
    mon = asyncio.create_task(sample_metrics(c, args.url, args.pool, level, args.metrics_every_s))
    try:
        await asyncio.gather(
            *(user_loop(c, args, wl, rng, t_count, t_stop, gauge, level) for _ in range(users))
        )
    finally:
        mon.cancel()
    level.peak_inflight, level.mean_inflight = gauge.peak, gauge.mean()
    return summarize(level, args.think_s)


def summarize(level: Level, think_s: float) -> dict:
    ss = level.samples
    ttfts = [s.ttft for s in ss if s.status == 200 and s.ttft is not None]
    tpots = [s.tpot for s in ss if s.status == 200 and s.tpot is not None]
    att = attainment(ss)
    lat = [s.end - s.start for s in ss if s.status == 200]
    r = sum(lat) / len(lat) if lat else 0.0
    return {
        "users": level.users,
        "n": len(ss),
        "failed": sum(1 for s in ss if s.status != 200),
        "n429": sum(1 for s in ss if s.status == 429),
        "n503": sum(1 for s in ss if s.status == 503),
        "ttft_p50": percentile(ttfts, 0.5),
        "ttft_p95": percentile(ttfts, 0.95),
        "tpot_p50": percentile(tpots, 0.5),
        "tpot_p95": percentile(tpots, 0.95),
        "att": att,
        "pass": {k: v >= PASS_RATIO for k, v in att.items()},
        "peak": level.peak_inflight,
        "gw_in_flight": level.gw_in_flight,
        "gw_capacity": level.gw_capacity,
        "mean_conc": level.mean_inflight,
        "little": level.users * r / (r + think_s) if r + think_s else 0.0,
        "mean_r": r,
    }


# ---------- report ----------


def _f(x: float | None, scale: float = 1.0, nd: int = 2) -> str:
    return "-" if x is None else f"{x * scale:.{nd}f}"


def render(rows: list[dict], args: argparse.Namespace) -> str:
    tiers = list(TIERS)
    cols = ["U", "n", "failed", "429/503", "TTFT p50/p95 (s)", "TPOT p50/p95 (ms)"]
    cols += [f"{t} ({TIERS[t].ttft_s:g}s/{TIERS[t].tpot_s * 1000:g}ms)" for t in tiers]
    cols += ["peak client / gw in-flight / gw cap", "mean conc vs Little"]
    lines = [
        f"SLO check through `{args.url}`: think Z={args.think_s:g}s ({'fixed' if args.think_fixed else 'exponential'}), "
        f"warmup {args.warmup_s:g}s, window {args.duration_s:g}s, pass at attainment >= {PASS_RATIO:.2f} "
        f"(share of ALL requests; failures are misses).",
        "",
        "| " + " | ".join(cols) + " |",
        "|" + "---|" * len(cols),
    ]
    for r in rows:
        cells = [
            str(r["users"]),
            str(r["n"]),
            str(r["failed"]),
            f"{r['n429']}/{r['n503']}",
            f"{_f(r['ttft_p50'])}/{_f(r['ttft_p95'])}",
            f"{_f(r['tpot_p50'], 1000, 1)}/{_f(r['tpot_p95'], 1000, 1)}",
        ]
        cells += [f"{r['att'][t]:.3f} {'PASS' if r['pass'][t] else 'FAIL'}" for t in tiers]
        cells += [
            f"{r['peak']} / {r['gw_in_flight']:g} / {r['gw_capacity']:g}",
            f"{r['mean_conc']:.2f} vs {r['little']:.2f} (R={r['mean_r']:.2f}s)",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


async def main(args: argparse.Namespace) -> None:
    wl = Workload(Path(args.spec), args.seed, args.max_in_tok, args.max_out_tok)
    rows = []
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    async with httpx.AsyncClient(limits=limits, timeout=None) as c:
        for u in args.users:
            print(f"U={u} ...", file=sys.stderr, flush=True)
            rows.append(await run_level(c, args, u, wl))
    out = render(rows, args)
    print(out)
    if args.out:
        Path(args.out).write_text(out)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url", nargs="?", default="http://localhost:18080", help="gateway base URL")
    ap.add_argument("--key", default="sk-dev-sales")
    ap.add_argument("--model", default="qwen3-4b")
    ap.add_argument(
        "--pool", default=None, help="pool label to read from /metrics; default: max over all pools"
    )
    ap.add_argument("--users", type=lambda s: [int(x) for x in s.split(",")], default=[4, 8, 16, 32, 64])
    ap.add_argument("--think-s", type=float, default=20.0)
    ap.add_argument("--think-fixed", action="store_true", help="constant think time instead of exponential")
    ap.add_argument("--duration-s", type=float, default=120.0)
    ap.add_argument("--warmup-s", type=float, default=20.0)
    ap.add_argument("--timeout-s", type=float, default=120.0, help="a request slower than this is a failure")
    ap.add_argument("--spec", default=str(SPEC))
    ap.add_argument("--max-in-tok", type=int, default=3000)
    ap.add_argument("--max-out-tok", type=int, default=256)
    ap.add_argument("--metrics-every-s", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="also write the markdown table here")
    return ap.parse_args(argv)


if __name__ == "__main__":
    asyncio.run(main(parse_args()))

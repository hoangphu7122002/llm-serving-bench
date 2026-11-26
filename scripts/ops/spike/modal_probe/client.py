"""Probes S1-S6 of docs/notes/34-modal-spike-plan.md against a deployed probe app.

    python scripts/ops/spike/modal_probe/client.py s1 \
        --url https://<ws>--probe-s1-serve.modal.run --minutes 1 5
    ... s2 --levels 100 300 600 --duration 30 | s3 | s5 --calls 200 | s6 --calls 50
    ... s4 --app probe-s4 --account backup --target 3        (needs the modal SDK and the account's token)
Each probe has a time cap and writes results/spike/<utc>_<probe>.json (light JSON, goes to git).
Run with the bench venv (httpx); s4 also needs the `modal` package (the uv tool python of the modal CLI).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx

_P = Path(__file__).resolve().parents
ROOT = _P[4] if len(_P) > 4 else Path("/tmp")
OUT = ROOT / "results" / "spike"


def percentile(xs: list[float], p: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


def summarize(xs: list[float]) -> dict:
    if not xs:
        return {"n": 0}
    return {
        "n": len(xs),
        "mean": round(statistics.fmean(xs), 4),
        "p50": round(percentile(xs, 50), 4),
        "p95": round(percentile(xs, 95), 4),
        "max": round(max(xs), 4),
    }


async def stream_once(
    client: httpx.AsyncClient, url: str, *, max_tokens=16, ttft_ms=200, tpot_ms=30, headers=None, body=None
) -> dict:
    """One streamed chat call. `ended`: done (got [DONE]) | cut (stream stopped early) | error."""
    body = body or {
        "model": "fake",
        "stream": True,
        "max_tokens": max_tokens,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
    }
    t0 = time.perf_counter()
    r: dict = {"ok": False, "status": None, "ttft_s": None, "total_s": None, "tokens": 0, "ended": "error"}
    try:
        async with client.stream("POST", f"{url}/v1/chat/completions", json=body, headers=headers) as resp:
            r["status"] = resp.status_code
            if resp.status_code != 200:
                r["error"] = (await resp.aread())[:200].decode(errors="replace")
                return r
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                if line == "data: [DONE]":
                    r["ended"] = "done"
                    break
                msg = json.loads(line[6:])
                r["container"] = msg.get("container")
                if msg["choices"][0]["delta"].get("content"):
                    if r["ttft_s"] is None:
                        r["ttft_s"] = time.perf_counter() - t0
                    r["tokens"] += 1
            else:
                r["ended"] = "cut"
    except Exception as e:  # a reset, a timeout, a 5xx body: the class of the error is the result
        r["error"] = f"{type(e).__name__}: {e}"[:200]
        r["ended"] = "cut" if r["tokens"] else "error"
    r["total_s"] = time.perf_counter() - t0
    r["ok"] = r["ended"] == "done"
    if r["ok"] and r["ttft_s"] is not None and r["tokens"] > 1:
        r["tpot_s"] = (r["total_s"] - r["ttft_s"]) / (r["tokens"] - 1)  # mean gap between content chunks
    return r


FOLLOW = False  # --follow: follow redirects (Modal answers a request older than ~150 s with 303)


def client(timeout_s: float, limits: int = 2000) -> httpx.AsyncClient:
    t = httpx.Timeout(timeout_s, connect=30.0)
    return httpx.AsyncClient(
        follow_redirects=FOLLOW,
        timeout=t,
        limits=httpx.Limits(max_connections=limits, max_keepalive_connections=limits),
    )


async def s1(url: str, minutes: list[float]) -> dict:
    """S1: one stream of `m` minutes (1 token / s); does it survive, and how does it end when it does not."""
    out = []
    async with client(timeout_s=max(minutes) * 60 + 120) as c:
        for m in minutes:
            r = await stream_once(c, url, max_tokens=int(m * 60), ttft_ms=500, tpot_ms=1000)
            out.append({"minutes": m, **r})
            print(
                f"[s1] {m} min -> {r['ended']} after {r['total_s']:.0f}s, {r['tokens']} tokens "
                f"{r.get('error', '')}"
            )
            if not r["ok"]:
                break  # a longer stream cannot do better
    return {"runs": out}


async def s2(url: str, levels: list[int], duration_s: float, tokens: int, tpot_ms: float) -> dict:
    """S2: `level` parallel streams held for `duration_s`: errors, status mix, TTFT (intended 200 ms)."""
    out = []
    async with client(timeout_s=120) as c:
        for level in levels:
            stop = time.perf_counter() + duration_s
            results: list[dict] = []

            async def worker(stop=stop, results=results):
                while time.perf_counter() < stop:
                    results.append(await stream_once(c, url, max_tokens=tokens, ttft_ms=200, tpot_ms=tpot_ms))

            await asyncio.gather(*(worker() for _ in range(level)))
            ok = [r for r in results if r["ok"]]
            row = {
                "level": level,
                "calls": len(results),
                "ok": len(ok),
                "failed": len(results) - len(ok),
                "status": {
                    str(s): sum(1 for r in results if r["status"] == s)
                    for s in {r["status"] for r in results}
                },
                "errors": sorted({r.get("error", "")[:60] for r in results if not r["ok"]})[:5],
                "ttft_s": summarize([r["ttft_s"] for r in ok if r["ttft_s"]]),
                "containers": len({r.get("container") for r in ok}),
            }
            out.append(row)
            print(
                f"[s2] {level}: {row['ok']}/{row['calls']} ok, ttft p95 {row['ttft_s'].get('p95')}, "
                f"containers {row['containers']}"
            )
    return {"rows": out}


async def s3(url: str, cap_s: float) -> dict:
    """S3: one request to a pool with no ready container; held until ready, timed out, or an error."""
    t0 = time.perf_counter()
    async with client(timeout_s=cap_s) as c:
        r = await stream_once(c, url, max_tokens=8)
    r["waited_s"] = round(time.perf_counter() - t0, 1)
    print(f"[s3] {r['ended']} status {r['status']} after {r['waited_s']} s {r.get('error', '')}")
    return r


async def s5(url: str, calls: int) -> dict:
    """S5a: how Modal spreads `calls` parallel calls over containers (ids come from the fake engine)."""
    async with client(timeout_s=120) as c:
        res = await asyncio.gather(*(stream_once(c, url, max_tokens=4, ttft_ms=300) for _ in range(calls)))
    counts: dict[str, int] = {}
    for r in res:
        counts[r.get("container") or "none"] = counts.get(r.get("container") or "none", 0) + 1
    print(f"[s5] {calls} calls over {len(counts)} containers: {counts}")
    return {"calls": calls, "per_container": counts, "failed": sum(1 for r in res if not r["ok"])}


async def s6(url: str, calls: int, headers: dict | None) -> dict:
    """S6: round trip of GET /health (sequential) and the time to the first byte of a stream."""
    rtt = []
    async with client(timeout_s=60) as c:
        for _ in range(calls):
            t0 = time.perf_counter()
            r = await c.get(f"{url}/health", headers=headers)
            rtt.append(time.perf_counter() - t0 if r.status_code == 200 else float("nan"))
        ttft = [
            (await stream_once(c, url, ttft_ms=0, tpot_ms=0, headers=headers))["ttft_s"] for _ in range(calls)
        ]
    return {
        "health_rtt_s": summarize([x for x in rtt if x == x]),
        "ttft_s_zero_delay": summarize([x for x in ttft if x]),
    }


async def s4(url: str, app: str, account: str | None, target: int, cap_s: float) -> dict:
    """S4: update_autoscaler(min_containers=target); time until `target` distinct containers answer."""
    import modal  # noqa: PLC0415  (only this probe needs the SDK)

    fn = modal.Function.from_name(app, "serve")
    t0 = time.perf_counter()
    await asyncio.to_thread(lambda: fn.update_autoscaler(min_containers=target))
    call_s = time.perf_counter() - t0
    seen: set[str] = set()
    first_at: dict[int, float] = {}
    async with client(timeout_s=cap_s) as c:
        while time.perf_counter() - t0 < cap_s and len(seen) < target:
            batch = await asyncio.gather(
                *(stream_once(c, url, max_tokens=2, ttft_ms=500) for _ in range(target * 4))
            )
            for r in batch:
                if r.get("container"):
                    seen.add(r["container"])
            first_at.setdefault(len(seen), round(time.perf_counter() - t0, 1))
            print(f"[s4] {len(seen)}/{target} containers after {time.perf_counter() - t0:.0f}s")
    await asyncio.to_thread(lambda: fn.update_autoscaler(min_containers=0))
    return {"update_call_s": round(call_s, 2), "target": target, "seconds_to_n_containers": first_at}


WORDS = "alpha river stone cloud engine paper window garden signal market planet orange silver".split()


def real_body(in_tokens: int, out_tokens: int, rng) -> dict:
    """An OpenAI chat body for a real engine: a unique head (no prefix-cache hit) and ~in_tokens of filler."""
    head = f"Request {rng.getrandbits(48):x}. Summarize the following notes in one short paragraph. "
    filler = " ".join(rng.choice(WORDS) for _ in range(int(in_tokens * 0.75)))
    return {
        "model": "default",
        "stream": True,
        "temperature": 0,
        "max_tokens": out_tokens,
        "messages": [{"role": "user", "content": head + filler}],
    }


async def s7(url: str, levels: list[int], duration_s: float, in_tokens: int, out_tokens: int) -> dict:
    """S7: closed-loop streams against a REAL engine, `level` in flight for `duration_s`: TTFT and TPOT.
    Run once against the engine on localhost (inside its container) and once through the Modal URL."""
    import random

    rng = random.Random(7)
    out = []
    async with client(timeout_s=300) as c:
        for level in levels:
            stop = time.perf_counter() + duration_s
            results: list[dict] = []

            async def worker(stop=stop, results=results):
                while time.perf_counter() < stop:
                    body = real_body(in_tokens, out_tokens, rng)
                    results.append(await stream_once(c, url, body=body))

            await asyncio.gather(*(worker() for _ in range(level)))
            ok = [r for r in results if r["ok"]]
            row = {
                "level": level,
                "in_tokens": in_tokens,
                "out_tokens": out_tokens,
                "calls": len(results),
                "ok": len(ok),
                "failed": len(results) - len(ok),
                "errors": sorted(
                    {
                        r.get("error", r.get("status") and str(r["status"]) or "")[:60]
                        for r in results
                        if not r["ok"]
                    }
                )[:5],
                "ttft_s": summarize([r["ttft_s"] for r in ok if r["ttft_s"] is not None]),
                "tpot_s": summarize([r["tpot_s"] for r in ok if "tpot_s" in r]),
            }
            out.append(row)
            t, p = row["ttft_s"], row["tpot_s"]
            print(
                f"[s7] {level}: {row['ok']}/{row['calls']} ok, ttft p50 {t.get('p50')} p95 {t.get('p95')}, "
                f"tpot p95 {p.get('p95')}"
            )
    return {"rows": out}


def save(name: str, data: dict) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{datetime.now(UTC):%Y%m%d-%H%M%S}_{name}.json"
    p.write_text(json.dumps(data, indent=2) + "\n")
    return p


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("probe", choices=["s1", "s2", "s3", "s4", "s5", "s6", "s7"])
    ap.add_argument("--url", required=True, help="base URL of the deployed probe, no trailing slash")
    ap.add_argument("--minutes", type=float, nargs="+", default=[1, 5])
    ap.add_argument("--levels", type=int, nargs="+", default=[100, 300])
    ap.add_argument("--duration", type=float, default=30)
    ap.add_argument("--tokens", type=int, default=60)
    ap.add_argument("--tpot-ms", type=float, default=30)
    ap.add_argument("--calls", type=int, default=100)
    ap.add_argument("--in-tokens", type=int, default=500, help="s7 prompt size")
    ap.add_argument("--out-tokens", type=int, default=150, help="s7 answer size")
    ap.add_argument("--cap", type=float, default=600, help="time cap in seconds (s3, s4)")
    ap.add_argument("--follow", action="store_true", help="follow redirects (303 after ~150 s on Modal)")
    ap.add_argument("--app", default="")
    ap.add_argument("--account", default=None)
    ap.add_argument("--target", type=int, default=3)
    ap.add_argument(
        "--header", action="append", default=[], help="KEY=VALUE, e.g. Modal-Key=... (S6 proxy auth)"
    )
    a = ap.parse_args(argv)
    global FOLLOW
    FOLLOW = a.follow
    url = a.url.rstrip("/")
    headers = dict(h.split("=", 1) for h in a.header) or None
    runs = {
        "s1": lambda: s1(url, a.minutes),
        "s2": lambda: s2(url, a.levels, a.duration, a.tokens, a.tpot_ms),
        "s3": lambda: s3(url, a.cap),
        "s4": lambda: s4(url, a.app, a.account, a.target, a.cap),
        "s5": lambda: s5(url, a.calls),
        "s6": lambda: s6(url, a.calls, headers),
        "s7": lambda: s7(url, a.levels, a.duration, a.in_tokens, a.out_tokens),
    }
    data = {"probe": a.probe, "url": url, "args": {k: v for k, v in vars(a).items() if k != "header"}}
    data["result"] = asyncio.run(runs[a.probe]())
    print("RESULT_JSON " + json.dumps(data["result"]))  # read by the Modal wrapper (s7_app.direct)
    if not os.environ.get("PROBE_NO_SAVE"):
        print(f"saved {save(a.probe, data)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

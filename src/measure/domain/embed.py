"""Embedding sidecar load (plan param VALIDATE_SIDECAR, note 26): open-loop Poisson calls and their verdict.

A small embedding model shares the LLM's GPU. While a validate level runs, calls arrive at `rate_per_s`
(Poisson: exponential gaps, independent of how fast the server answers = open loop), each with
`input_tokens` tokens of text. Per level: n, n_failed, p50 / p95 / p99 latency (ms) of the calls SENT in the
LLM's measurement window, and the verdict against the owner's limit (p95 <= 100 ms per call).
"""

from __future__ import annotations

import random
from collections.abc import Iterator

EMBED_P95_LIMIT_MS = 100.0  # owner's criterion: one call of <= 512 input tokens
MAX_FAILED_SHARE = 0.01  # more failed calls than this = the sidecar does not serve, whatever the latency


def poisson_times(rate_per_s: float, rng: random.Random) -> Iterator[float]:
    """Send times (s from the start, ascending, endless) of a Poisson stream at `rate_per_s`."""
    if rate_per_s <= 0:
        raise ValueError(f"rate_per_s must be > 0, got {rate_per_s}")
    t = 0.0
    while True:
        t += rng.expovariate(rate_per_s)
        yield t


def _pct(values: list[float], q: float) -> float | None:
    """Linear-interpolated percentile (numpy's default), None for no values."""
    if not values:
        return None
    v = sorted(values)
    pos = q * (len(v) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (pos - lo) * (v[hi] - v[lo])


def embed_summary(
    calls: list[dict],
    window_start: float | None = None,
    window_end: float | None = None,
    limit_ms: float = EMBED_P95_LIMIT_MS,
) -> dict:
    """levels/<stem>.embed.json of one level. calls = [{t_send, latency_s, status}] (status "ok" = served);
    only calls sent in [window_start, window_end) count (None = all). Percentiles over the ok calls.
    verdict: "pass" when p95 <= limit_ms and failed share <= MAX_FAILED_SHARE, "no-data" without ok calls."""
    inside = [
        c
        for c in calls
        if (window_start is None or c["t_send"] >= window_start)
        and (window_end is None or c["t_send"] < window_end)
    ]
    ok = [c["latency_s"] * 1000 for c in inside if c["status"] == "ok"]
    n, n_failed = len(inside), len(inside) - len(ok)
    p50, p95, p99 = (_pct(ok, q) for q in (0.50, 0.95, 0.99))
    if not ok:
        verdict = "no-data"
    elif p95 <= limit_ms and n_failed <= MAX_FAILED_SHARE * n:
        verdict = "pass"
    else:
        verdict = "fail"
    return {
        "n": n,
        "n_failed": n_failed,
        "p50_ms": p50,
        "p95_ms": p95,
        "p99_ms": p99,
        "limit_p95_ms": limit_ms,
        "verdict": verdict,
    }


# ---- embedding capacity probe (PROBE_MODE embedding, note 29): the embedding model ALONE on its GPU -------
# Closed loop: C clients, each sends its next /v1/embeddings call as soon as the last one returns. A request
# mode fixes the shape of one call: `inputs` texts of `tokens` tokens each (single = query, batch = indexing).

EMBED_REQUESTS = {"single": {"inputs": 1, "tokens": 512}, "batch": {"inputs": 32, "tokens": 512}}


def request_modes(cfg: dict | None) -> dict[str, dict]:
    """`embed.requests` of a probe experiment → {name: {inputs, tokens, concurrency}}, checked; unset =
    EMBED_REQUESTS. `concurrency` = the mode's own ladder (None = the probe's)."""
    out = {}
    for name, m in (cfg or EMBED_REQUESTS).items():
        inputs, tokens = int(m.get("inputs", 1)), int(m.get("tokens", 512))
        if inputs < 1 or tokens < 1:
            raise ValueError(f"embed request {name}: inputs and tokens must be >= 1, got {inputs}, {tokens}")
        out[name] = {"inputs": inputs, "tokens": tokens, "concurrency": m.get("concurrency")}
    return out


def request_inputs(texts: list[str], inputs: int, i: int) -> list[str]:
    """The texts of call i: `inputs` consecutive texts of the pool, wrapping (call i+1 goes on after i)."""
    return [texts[(i * inputs + k) % len(texts)] for k in range(inputs)]


def ladder_stats(calls: list[dict], window_start: float, window_end: float, inputs: int, tokens: int) -> dict:
    """One ladder level. calls = [{t_send, latency_s, status}]; a call counts when it ENDS inside
    [window_start, window_end) (closed loop: throughput = completions per second). Rates and percentiles over
    the ok calls; tokens/s = ok calls x inputs x tokens (the requested length, not the server's count)."""
    window_s = window_end - window_start
    inside = [c for c in calls if window_start <= c["t_send"] + c["latency_s"] < window_end]
    ok = [c["latency_s"] * 1000 for c in inside if c["status"] == "ok"]
    rate = len(ok) / window_s if window_s > 0 else 0.0
    r1 = lambda x: None if x is None else round(x, 1)  # noqa: E731
    return {
        "n": len(inside),
        "n_failed": len(inside) - len(ok),
        "calls_per_s": round(rate, 2),
        "inputs_per_s": round(rate * inputs, 1),
        "tokens_per_s": round(rate * inputs * tokens),
        "p50_ms": r1(_pct(ok, 0.50)),
        "p95_ms": r1(_pct(ok, 0.95)),
        "p99_ms": r1(_pct(ok, 0.99)),
        "max_ms": r1(max(ok) if ok else None),
        "window_s": round(window_s, 1),
    }


def _pick(row: dict) -> dict:
    return {k: row[k] for k in ("concurrency", "calls_per_s", "inputs_per_s", "tokens_per_s", "p95_ms")}


def capacity_at_slo(rows: list[dict], limit_ms: float = EMBED_P95_LIMIT_MS) -> dict | None:
    """The level with the most calls/s among the ok levels with p95 <= limit_ms and 0 failed calls (rows of
    ONE variant x request mode); None = no level meets the limit."""
    good = [
        r
        for r in rows
        if r.get("status", "ok") == "ok" and r["n"] and not r["n_failed"] and r["p95_ms"] <= limit_ms
    ]
    return _pick(max(good, key=lambda r: r["calls_per_s"])) if good else None


def saturation(rows: list[dict]) -> dict | None:
    """The level with the most tokens/s over all ok levels, whatever the latency: the throughput ceiling."""
    good = [r for r in rows if r.get("status", "ok") == "ok" and r["n"] and r["n"] > r["n_failed"]]
    return _pick(max(good, key=lambda r: r["tokens_per_s"])) if good else None


def embed_capacity(rows: list[dict], limit_ms: float = EMBED_P95_LIMIT_MS) -> list[dict]:
    """Per (variant, request mode): capacity at the query SLO + saturation (probe/embed-capacity.json)."""
    out = []
    for v, q in sorted({(r["variant"], r["request"]) for r in rows}):
        mine = [r for r in rows if (r["variant"], r["request"]) == (v, q)]
        at_slo, sat = capacity_at_slo(mine, limit_ms), saturation(mine)
        out.append(
            {"variant": v, "request": q, "limit_p95_ms": limit_ms, "at_slo": at_slo, "saturation": sat}
        )
    return out

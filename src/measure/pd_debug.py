"""PD debug matrix (session 16b, docs/notes/18): which KV-transfer setting survives load on 2 x L4? PURE.

The plan param PD_DEBUG (JSON) names a list of variants; each is one prefill + one decode engine (policy pd,
gateway.policies) started fresh, probed through the router, then stopped:

    {"replicas": {...pd replica spec shared by every variant...},
     "engine_args": {"disable-cuda-graph": true, ...},   # over the experiment's flags, every variant
     "probe": {"sequential": 3, "levels": [2, 4, 8, 16, 64], ...},
     "variants": [{"name": "tcp-base", "transfer_backend": "mooncake_tcp", "env": {...},
                   "engine_args": {"page-size": 16}, "role_args": {...}, "restart_decode": true,
                   "needs_module": "nixl._api", "why": "..."}, ...]}

Per variant the adapter records: engines ready (s), one sequential request after another, then waves of
concurrent requests (levels), then an open-loop rate phase; each request = ok / error text / TTFT / total.
This module turns that into a verdict and the summary table, and scans the engine logs for the known
failure lines (Mooncake TCP queue-full, session failed, "Decode instance could be dead", ...).
"""

from __future__ import annotations

import json
import re
from statistics import median

from gateway.policies import replica_spec

VARIANT_KEYS = {
    "name",
    "why",
    "transfer_backend",
    "fake_transfer",
    "env",
    "engine_args",
    "role_args",
    "restart_decode",
    "needs_module",
}
PROBE_DEFAULTS = {
    "sequential": 3,  # one request after another (the first may pay a ~110 s first-use cost, note 18)
    "levels": [2, 4, 8, 16, 64],  # concurrent requests per wave (a cap on in-flight PD requests)
    "waves": 2,  # waves per level
    "last_level_waves": 3,  # the biggest level once more (the 16a failure came under load)
    "long_share": 0.25,  # share of long prompts in a wave
    "long_tokens": 3200,  # ~tokens of a long prompt (3k+, like the 16a tail)
    "short_tokens": 60,
    "max_tokens": 32,
    "rate_rps": 4.0,  # open loop: sglang #23272 failed at ~4 req/s
    "rate_s": 60,
    "first_timeout_s": 300,  # the very first request (16a: 109.6 s before the prefill even ran it)
    "timeout_s": 120,
    "ready_timeout_s": 600,
    "variant_timeout_s": 480,  # hard bound of one variant's probes
    "chars_per_token": 3.8,
}
QUICK_PROBE = {  # dry runs / tests: same phases, seconds instead of minutes
    "sequential": 2,
    "levels": [2, 4],
    "waves": 1,
    "last_level_waves": 1,
    "long_tokens": 200,
    "max_tokens": 4,
    "rate_rps": 4.0,
    "rate_s": 2,
    "first_timeout_s": 30,
    "timeout_s": 30,
    "ready_timeout_s": 60,
    "variant_timeout_s": 120,
}
# engine-log lines that name the failure (16a, note 18 §2): pattern name -> regex
LOG_PATTERNS = {
    "queue_full": r"TCP lane queue-full rejection",
    "session_failed": r"Session \S+ failed",
    "send_failed": r"Failed to send kv chunk",
    "decode_dead": r"Decode instance could be dead",
    "prefill_dead": r"Failed to get kvcache from prefill instance",
    "addr_in_use": r"Cannot assign requested address|Address already in use",
    "asio": r"ASIO exception",
    "bad_address": r"Bad address",
    "probe_recovered": r"recovered via probe",
    "timeout": r"[Tt]imed? ?out",
    "traceback": r"Traceback \(most recent call last\)",
}
FIRST_ERROR = re.compile(
    "|".join(LOG_PATTERNS[k] for k in ("queue_full", "session_failed", "send_failed", "decode_dead",
                                        "prefill_dead", "addr_in_use", "asio", "bad_address", "traceback"))
)  # fmt: skip
OK_FINISH = {None, "stop", "length", "tool_calls"}


# ---- variants -------------------------------------------------------------------------------------------


def probe_settings(spec: dict | None, quick: bool = False) -> dict:
    """PROBE_DEFAULTS, then the plan's `probe`, then (dry runs) QUICK_PROBE."""
    out = {**PROBE_DEFAULTS, **((spec or {}).get("probe") or {})}
    bad = set(out) - set(PROBE_DEFAULTS)
    if bad:
        raise ValueError(f"pd-debug probe: unknown keys {sorted(bad)}")
    if quick:
        out |= QUICK_PROBE
    if not out["levels"] or min(out["levels"]) < 1 or not 0 <= out["long_share"] <= 1:
        raise ValueError(f"pd-debug probe: bad levels / long_share in {out}")
    return out


def variants(spec: dict) -> list[dict]:
    """The plan's variants, checked and filled: each gets its own full replica spec (gateway.policies), its
    engine flags (shared `engine_args`, then the variant's), its environment (shared `replicas.engine_env`,
    then the variant's `env`). Names are unique and safe as directory names."""
    base = dict(spec.get("replicas") or {})
    base.setdefault("n", 2)
    base.setdefault("policy", "pd")
    base.setdefault("roles", ["prefill", "decode"])
    if base["policy"] != "pd":
        raise ValueError("pd-debug: replicas.policy must be pd")
    shared_args = dict(spec.get("engine_args") or {})
    out, seen = [], set()
    for v in spec.get("variants") or []:
        bad = set(v) - VARIANT_KEYS
        if bad:
            raise ValueError(f"pd-debug variant {v.get('name')!r}: unknown keys {sorted(bad)}")
        name = str(v.get("name", ""))
        if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]{0,40}", name) or name in seen:
            raise ValueError(f"pd-debug: variant name {name!r} missing, unsafe or repeated")
        seen.add(name)
        rep = {**base, "engine_env": {**(base.get("engine_env") or {}), **(v.get("env") or {})}}
        if "transfer_backend" in v:
            rep["transfer_backend"] = v["transfer_backend"]
        if "fake_transfer" in v:
            rep["fake_transfer"] = v["fake_transfer"]
        if "role_args" in v:
            rep["role_args"] = v["role_args"]
        out.append(
            {
                "name": name,
                "why": v.get("why", ""),
                "replicas": replica_spec(rep),
                "engine_args": {**shared_args, **(v.get("engine_args") or {})},
                "restart_decode": bool(v.get("restart_decode", False)),
                "needs_module": v.get("needs_module"),
            }
        )
    if not out:
        raise ValueError("pd-debug: no variants")
    return out


# ---- requests -------------------------------------------------------------------------------------------

FILLER = (
    "The quarterly report lists revenue, costs, headcount and open risks for every region. "
    "Each section repeats the numbers from the previous quarter so readers can compare them. "
)


def prompt(i: int, long: bool, settings: dict) -> str:
    """A unique prompt (request id first: no prefix-cache hit between requests) of ~long_tokens or
    ~short_tokens tokens (chars / chars_per_token)."""
    tokens = settings["long_tokens"] if long else settings["short_tokens"]
    head = f"Request {i}. Summarize the text below in one sentence.\n"
    chars = int(tokens * settings["chars_per_token"])
    body = (FILLER * (chars // len(FILLER) + 1))[: max(0, chars - len(head))]
    return head + body


def wave_kinds(n: int, long_share: float) -> list[bool]:
    """Which requests of a wave of n are long: round(n * share), spread evenly (deterministic)."""
    k = round(n * long_share)
    return [k > 0 and (i * k) // n != ((i + 1) * k) // n for i in range(n)]


def body(i: int, long: bool, settings: dict) -> dict:
    return {
        "model": "default",
        "messages": [{"role": "user", "content": prompt(i, long, settings)}],
        "max_tokens": settings["max_tokens"],
        "temperature": 0,
        "stream": True,
    }


def classify_stream(status: int, lines: list[str]) -> tuple[bool, str | None, int]:
    """(ok, error text, content chunks) of one streamed chat answer. An HTTP 200 is NOT enough: SGLang
    reports a failed KV transfer inside the stream (an `error` object or finish_reason abort), and the
    16a router logged every request as 200."""
    if status != 200:
        return False, f"HTTP {status}: {' '.join(lines)[:300]}", 0
    n, done = 0, False
    for line in lines:
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            done = True
            continue
        try:
            chunk = json.loads(data)
        except json.JSONDecodeError:
            return False, f"bad chunk: {data[:200]}", n
        if "error" in chunk:
            err = chunk["error"]
            return False, (err.get("message") if isinstance(err, dict) else str(err))[:300], n
        for choice in chunk.get("choices") or []:
            fin = choice.get("finish_reason")
            if isinstance(fin, dict):  # SGLang native form {"type": "abort", "message": ...}
                return False, f"finish_reason {fin.get('type')}: {fin.get('message', '')}"[:300], n
            if fin not in OK_FINISH:
                return False, f"finish_reason {fin}", n
            if (choice.get("delta") or {}).get("content"):
                n += 1
    if n == 0:
        return False, "empty answer", 0
    if not done:
        return False, "stream ended without [DONE]", n
    return True, None, n


# ---- summaries ------------------------------------------------------------------------------------------


def _q(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    return round(s[min(len(s) - 1, int(q * len(s)))], 3)


def phase_summary(records: list[dict]) -> dict:
    """One probe phase: counts, TTFT p50 / max of the ok requests, total p50, the first error text."""
    ok = [r for r in records if r.get("ok")]
    ttft = [r["ttft_s"] for r in ok if r.get("ttft_s") is not None]
    errs = [r for r in records if not r.get("ok")]
    first = min(errs, key=lambda r: r.get("t", 0), default=None)
    return {
        "n": len(records),
        "ok": len(ok),
        "errors": len(errs),
        "ttft_p50_s": round(median(ttft), 3) if ttft else None,
        "ttft_max_s": round(max(ttft), 3) if ttft else None,
        "total_p50_s": _q([r["total_s"] for r in ok if r.get("total_s") is not None], 0.5),
        "first_error": None if first is None else first.get("error"),
        "long_ok": sum(1 for r in ok if r.get("long")),
        "long_n": sum(1 for r in records if r.get("long")),
    }


def scan_log(text: str, context: int = 6) -> dict:
    """Counts of the known failure lines in one engine log, and the first one with the lines before it
    (what happened right before the first failure: the 16a question)."""
    lines = text.splitlines()
    counts = {k: sum(1 for ln in lines if re.search(p, ln)) for k, p in LOG_PATTERNS.items()}
    first, before = None, []
    for i, ln in enumerate(lines):
        if FIRST_ERROR.search(ln):
            first = ln.strip()[:400]
            before = [x.strip()[:300] for x in lines[max(0, i - context) : i]]
            break
    return {"counts": counts, "first_error": first, "before_first_error": before}


def verdict(rec: dict) -> str:
    """One word-ish verdict of a variant record (see note 18 §4 for how to read it)."""
    if rec.get("skipped"):
        return f"SKIPPED ({rec['skipped']})"
    if not rec.get("ready"):
        return "NO START"
    phases = rec.get("phases") or {}
    seq = phases.get("sequential")
    if seq is None or seq["ok"] == 0:
        return "SEQUENTIAL FAILS"
    for name, p in phases.items():
        if p["errors"]:
            return f"FAILS at {name}" + (" (recovers)" if _recovers(rec, name) else "")
    if rec.get("error"):
        return f"ABORTED ({rec['error'][:60]})"
    return "OK"


def _recovers(rec: dict, failed: str) -> bool:
    """A later phase (or the decode restart) is clean again after the first failing phase."""
    names = list((rec.get("phases") or {}).keys())
    later = names[names.index(failed) + 1 :]
    return any(rec["phases"][n]["errors"] == 0 and rec["phases"][n]["n"] > 0 for n in later)


def _fmt(x) -> str:
    return "-" if x is None else (f"{x:.2f}" if isinstance(x, float) else str(x))


def summary_table(records: list[dict]) -> str:
    """Markdown: one row per variant (verdict, ready, sequential, each concurrency level, rate phase,
    TTFT p50 at the biggest level, Mooncake queue-full / session-failed counts, first error)."""
    levels: list[str] = []
    for r in records:
        for name in r.get("phases") or {}:
            if name.startswith("c") and name not in levels:
                levels.append(name)
    head = ["variant", "verdict", "ready s", "seq ok", *levels, "rate ok", "ttft p50 (last level)",
            "queue-full", "session failed", "first error"]  # fmt: skip
    rows = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in records:
        ph = r.get("phases") or {}

        def cell(name: str, ph: dict = ph) -> str:
            p = ph.get(name)
            return "-" if p is None else f"{p['ok']}/{p['n']}"

        last = ph.get(levels[-1]) if levels else None
        logs = r.get("logs") or {}
        qf = sum((v.get("counts") or {}).get("queue_full", 0) for v in logs.values())
        sf = sum((v.get("counts") or {}).get("session_failed", 0) for v in logs.values())
        first = next((p["first_error"] for p in ph.values() if p.get("first_error")), None) or r.get("error")
        rows.append(
            "| "
            + " | ".join(
                [
                    r["name"],
                    verdict(r),
                    _fmt(r.get("ready_s")),
                    cell("sequential"),
                    *[cell(n) for n in levels],
                    cell("rate"),
                    _fmt(last and last.get("ttft_p50_s")),
                    str(qf),
                    str(sf),
                    (first or "-").replace("|", "/")[:120],
                ]
            )
            + " |"
        )
    return "\n".join(rows) + "\n"


# ---- sockets --------------------------------------------------------------------------------------------

TCP_STATES = {"01": "established", "06": "time_wait", "08": "close_wait", "0A": "listen", "02": "syn_sent"}


def tcp_states(proc_net_tcp: str) -> dict[str, int]:
    """Socket counts per state of a /proc/net/tcp (or tcp6) text: ephemeral-port pressure shows up as many
    time_wait (connection churn, sglang #23272's 'Cannot assign requested address')."""
    out = {name: 0 for name in TCP_STATES.values()} | {"total": 0}
    for line in proc_net_tcp.splitlines()[1:]:
        parts = line.split()
        if len(parts) < 4:
            continue
        out["total"] += 1
        name = TCP_STATES.get(parts[3].upper())
        if name:
            out[name] += 1
    return out

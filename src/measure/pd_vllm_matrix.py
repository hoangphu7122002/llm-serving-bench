"""vLLM PD debug matrix (plan pd-debug-vllm, note 19): which variant of vLLM's KV transfer works on 2 x L4,
and how well. PURE: variant specs, stage plans, summaries, Prometheus text, log scanning, the verdict table.

A variant = the plan's base replica spec (VALIDATE_REPLICAS, pd_protocol vllm) + overrides:
    {"kv_connector": "NixlConnector", "engine_env": {"UCX_TLS": "^cuda_ipc"}, "kv_extra": {...},
     "kv_load_failure_policy": "recompute", "kv_buffer_device": "cpu", "engine_args": {...}}
engine_env and kv_extra are merged over the base's; engine_args go over the shared engine flags; the rest
replaces. Stages run in order on the started pair; a stage below MIN_OK of successes ends the variant (later
stages: "skipped (earlier stage failed)"), so a broken KV path costs about a minute, not ten.
"""

from __future__ import annotations

import re
import statistics

VARIANT_KEYS = {"kv_connector", "engine_env", "kv_extra", "kv_load_failure_policy", "kv_buffer_device",
                "engine_args", "note"}  # fmt: skip
MERGED = ("engine_env", "kv_extra")
DEFAULT_STAGES = [
    {"name": "seq", "concurrency": 1, "n": 3},  # V0: one request at a time
    {"name": "c4", "concurrency": 4, "n": 8},
    {"name": "c16", "concurrency": 16, "n": 32},
    {"name": "c64", "concurrency": 64, "n": 64},
    {"name": "rate4", "rate": 4.0, "duration_s": 45},  # sustained ~4 req/s, open loop
]
DEFAULT_PROMPT_TOKENS = [512, 2048, 6000]  # cycled; KV = tokens x 72 KiB (FP8, 36 layers x 8 heads x 128 x 2)
KV_BYTES_PER_TOKEN = 36 * 8 * 128 * 2  # 73 728 B: Qwen3-4B, FP8 KV
MIN_OK = 0.5  # a stage below this share of successes ends the variant
ERROR_RE = re.compile(
    r"(Traceback|\bERROR\b|Error:|Exception|failed|Failed|FAILED|Timeout|timed out|refused)"
)
KV_LOG_RE = re.compile(r"KV Transfer metrics:.*?Throughput \(MB/s\)=([\d.]+)")
PROM_KEYS = (  # summed over label sets, both engines
    "vllm:nixl_bytes_transferred_sum",
    "vllm:nixl_bytes_transferred_count",
    "vllm:nixl_xfer_time_seconds_sum",
    "vllm:nixl_num_failed_transfers_total",
    "vllm:nixl_num_failed_notifications_total",
    "vllm:nixl_num_kv_expired_reqs_total",
)


def variant_spec(base: dict, overrides: dict) -> tuple[dict, dict]:
    """(replica spec, extra engine flags) of one variant."""
    bad = set(overrides) - VARIANT_KEYS
    if bad:
        raise ValueError(f"variant: unknown keys {sorted(bad)} (allowed: {sorted(VARIANT_KEYS)})")
    spec = dict(base)
    for k, v in overrides.items():
        if k in ("engine_args", "note"):
            continue
        spec[k] = {**(base.get(k) or {}), **(v or {})} if k in MERGED else v
    return spec, dict(overrides.get("engine_args") or {})


def check_stages(stages: list[dict]) -> list[dict]:
    """Stage list checked: each has a unique name and either concurrency + n or rate + duration_s."""
    names = [s.get("name") for s in stages]
    if not stages or len(set(names)) != len(names) or None in names:
        raise ValueError(f"stages: need unique names, got {names}")
    for s in stages:
        closed = {"concurrency", "n"} <= set(s)
        open_ = {"rate", "duration_s"} <= set(s)
        if closed == open_:
            raise ValueError(f"stage {s['name']}: give concurrency + n, or rate + duration_s")
    return stages


def stage_requests(stage: dict) -> int:
    return (
        int(stage["n"]) if "n" in stage else max(1, round(float(stage["rate"]) * float(stage["duration_s"])))
    )


def prompt_tokens(i: int, lengths: list[int] = DEFAULT_PROMPT_TOKENS) -> int:
    return lengths[i % len(lengths)]


def _pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))], 4)


def summarize_stage(name: str, results: list[dict]) -> dict:
    """results: one dict per request {ok, status, ttft_s, total_s, tokens, prompt_tokens, error}."""
    ok = [r for r in results if r.get("ok")]
    ttft = [r["ttft_s"] for r in ok if r.get("ttft_s") is not None]
    errors = [r.get("error") for r in results if not r.get("ok") and r.get("error")]
    return {
        "stage": name,
        "n": len(results),
        "ok": len(ok),
        "failed": len(results) - len(ok),
        "ok_share": round(len(ok) / len(results), 3) if results else 0.0,
        "ttft_p50_s": _pct(ttft, 0.5),
        "ttft_p90_s": _pct(ttft, 0.9),
        "ttft_max_s": max(ttft) if ttft else None,
        "total_p50_s": _pct([r["total_s"] for r in ok if r.get("total_s") is not None], 0.5),
        "statuses": dict(sorted(_count(str(r.get("status")) for r in results).items())),
        "first_error": errors[0] if errors else None,
    }


def _count(xs) -> dict:
    out: dict = {}
    for x in xs:
        out[x] = out.get(x, 0) + 1
    return out


def stage_passed(summary: dict) -> bool:
    return summary["n"] > 0 and summary["ok_share"] >= MIN_OK


def parse_prom(text: str) -> dict[str, float]:
    """Prometheus text → {series name: value summed over its label sets} (comments and buckets dropped)."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name_labels, _, rest = line.partition(" ")
        name = name_labels.split("{", 1)[0]
        if name.endswith("_bucket"):
            continue
        try:
            value = float(rest.split()[0])
        except (ValueError, IndexError):
            continue
        out[name] = out.get(name, 0.0) + value
    return out


def kv_metrics(per_engine: list[dict[str, float]]) -> dict:
    """NIXL counters summed over the engines (push: the prefill side moves the KV, pull: the decode side) and
    the transfer bandwidth = bytes / transfer seconds (None when nothing was recorded)."""
    tot = {k: sum(m.get(k, 0.0) for m in per_engine) for k in PROM_KEYS}
    secs, nbytes = tot["vllm:nixl_xfer_time_seconds_sum"], tot["vllm:nixl_bytes_transferred_sum"]
    return {
        "transfers": int(tot["vllm:nixl_bytes_transferred_count"]),
        "kv_gb": round(nbytes / 1e9, 3),
        "xfer_s": round(secs, 3),
        "kv_gbps": round(nbytes / secs / 1e9, 3) if secs > 0 and nbytes > 0 else None,
        "failed_transfers": int(tot["vllm:nixl_num_failed_transfers_total"]),
        "failed_notifications": int(tot["vllm:nixl_num_failed_notifications_total"]),
        "kv_expired_reqs": int(tot["vllm:nixl_num_kv_expired_reqs_total"]),
    }


def log_throughputs(text: str) -> list[float]:
    """MB/s of every 'KV Transfer metrics: … Throughput (MB/s)=x' line vLLM logs (NIXL)."""
    return [float(m) for m in KV_LOG_RE.findall(text)]


def first_error(text: str, before: int = 5) -> str | None:
    """The first error-looking log line with the `before` lines that preceded it (what led to it)."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if ERROR_RE.search(line):
            return "\n".join(lines[max(0, i - before) : i + 1])[-1500:]
    return None


def router_stats(rows: list[dict]) -> dict:
    """From requests.router.jsonl (vLLM pd): how many prefill answers carried kv_transfer_params, prefill_s
    and decode_first_s medians (decode_first_s ≈ KV transfer + first decode step)."""
    pre = [r["prefill_s"] for r in rows if r.get("prefill_s") is not None and r.get("status") == 200]
    dec = [
        r["decode_first_s"] for r in rows if r.get("decode_first_s") is not None and r.get("status") == 200
    ]
    return {
        "requests": len(rows),
        "kv_params_missing": sum(1 for r in rows if r.get("kv") is False),
        "prefill_s_p50": round(statistics.median(pre), 4) if pre else None,
        "decode_first_s_p50": round(statistics.median(dec), 4) if dec else None,
        "non_200": sum(1 for r in rows if r.get("status") != 200),
    }


def verdict(result: dict) -> str:
    """One word per variant: not run · no start (engines never healthy) · no kv path (smoke failed) · broken
    (sequential fails) · degrades (fails under load) · works (partial: the deadline cut stages) · works."""
    if result.get("skipped"):
        return "not run"
    if not result.get("started"):
        return "no start"
    if not result.get("smoke_ok"):
        return "no kv path"
    stages = result.get("stages") or []
    if not stages or not stage_passed(stages[0]):
        return "broken"
    if any(s.get("failed") for s in stages):
        return "degrades"
    return "works (partial)" if any(s.get("skipped") for s in stages) else "works"


def _fmt(x) -> str:
    return "-" if x is None else str(x)


def table(results: list[dict], stage_names: list[str]) -> str:
    """Markdown verdict table, one row per variant (in run order)."""
    head = [
        "variant",
        "verdict",
        "ready_s",
        *stage_names,
        "TTFT p50 c16 (s)",
        "KV GB/s",
        "expired",
        "first error",
    ]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in results:
        by = {s["stage"]: s for s in r.get("stages") or []}
        cells = [
            r["name"],
            r.get("verdict") or verdict(r),
            _fmt(r.get("ready_s")),
            *[
                ("skip" if by[n].get("skipped") else f"{by[n]['ok']}/{by[n]['n']}") if n in by else "-"
                for n in stage_names
            ],
            _fmt((by.get("c16") or {}).get("ttft_p50_s")),
            _fmt((r.get("kv") or {}).get("kv_gbps")),
            _fmt((r.get("kv") or {}).get("kv_expired_reqs")),
            (r.get("error") or "").splitlines()[-1][:120].replace("|", "/") if r.get("error") else "",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"

"""Scrape Prometheus /metrics of the Dynamo frontend and workers every N seconds (plan dynamo-a100).

    python scripts/vendors/dynamo/scrape.py --every-s 5 --out run/dynamo-metrics.jsonl \
        frontend=http://127.0.0.1:8000/metrics gpu0=http://127.0.0.1:8001/metrics gpu1=http://127.0.0.1:8002/metrics

Started by scripts/vendors/dynamo/launch.sh next to the frontend and the workers; stopped with them. Stdlib only (runs
in any venv). Output: one JSON line per source and tick, {"t": epoch s, "src": name, "lines": [kept sample lines]} or
{"t", "src", "error"} while a source is not up yet. Kept: the series named in KEEP (histogram sums / counts, counters,
gauges; buckets dropped), so a 30-min run stays a few MB. scripts/analysis/dynamo_compare.py cuts them by the
levels' window_epoch: queue wait, prefill time and NIXL transfer time per worker, separately (the L4 PD lesson, note
18: the queue, not the copy, was the problem).
Never exits on a scrape error (a dead scraper would stop the launcher, which stops on the first child that exits).
"""

# ruff: noqa: E501  (docstring and comment lines)
from __future__ import annotations

import argparse
import json
import signal
import sys
import time
import urllib.request

KEEP = (
    "dynamo_frontend_",  # TTFT / ITL / request duration histograms, queued / inflight / active requests
    "dynamo_component_",  # worker-side request counters and durations (names UNVERIFIED for v1.6.0)
    "vllm:request_queue_time_seconds",  # time in the engine's WAITING queue (per worker: prefill vs decode side)
    "vllm:request_prefill_time_seconds",
    "vllm:request_decode_time_seconds",
    "vllm:time_to_first_token_seconds",
    "vllm:num_requests_waiting",
    "vllm:num_requests_running",
    "vllm:kv_cache_usage_perc",
    "vllm:prefix_cache_queries",
    "vllm:prefix_cache_hits",
    "vllm:nixl_",  # KV transfer: xfer time, bytes, failures (vLLM NixlConnector stats; names as in vLLM 0.30.0)
)


def keep(text: str) -> list[str]:
    """Sample lines of the kept series; comments and histogram buckets dropped."""
    out = []
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name = line.split("{", 1)[0].split(" ", 1)[0]
        if name.endswith("_bucket") or not name.startswith(KEEP):
            continue
        out.append(line)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--every-s", type=float, default=5.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("sources", nargs="+", help="name=url")
    a = ap.parse_args(argv)
    sources = [s.split("=", 1) for s in a.sources]
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    with open(a.out, "a", buffering=1) as f:
        while True:
            for name, url in sources:
                t = round(time.time(), 3)
                try:
                    with urllib.request.urlopen(url, timeout=3) as r:
                        rec = {"t": t, "src": name, "lines": keep(r.read().decode(errors="replace"))}
                except Exception as e:  # noqa: BLE001 — a source not up yet, or gone: record and go on
                    rec = {"t": t, "src": name, "error": f"{type(e).__name__}: {e}"[:200]}
                f.write(json.dumps(rec) + "\n")
            time.sleep(a.every_s)


if __name__ == "__main__":
    sys.exit(main())

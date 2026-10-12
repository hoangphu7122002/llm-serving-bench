"""make route — the replica router: one URL in front of N running engines (G3 2xL4, note 16).

    PYTHONPATH=src python -m cli.route --upstream http://127.0.0.1:30001 --upstream http://127.0.0.1:30002 \\
        --port 8000 --policy least_loaded [--long-threshold-tokens 3000 --long-replicas 1] [--log r.jsonl]

Policies: round_robin · least_loaded · length_aware · prefix_hash (src/gateway/domain.py). The load generator
points at http://<host>:<port> unchanged; streaming passes through. In a capacity run the launcher
(measure/adapters/replicas.py, experiment key `replicas:`) starts this itself.
Outputs: none besides the optional --log (JSONL, one line per request) and GET /router/stats.
Stops on SIGTERM / SIGINT (closes upstream connections, flushes the log).
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import signal
from pathlib import Path

from gateway.adapters import Proxy, serve
from gateway.domain import DEFAULT_CHARS_PER_TOKEN, DEFAULT_THRESHOLD, POLICIES, Router


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--upstream", action="append", required=True, help="engine base URL, once per replica")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--policy", choices=POLICIES, default="round_robin")
    ap.add_argument("--long-threshold-tokens", type=int, default=DEFAULT_THRESHOLD, help="length_aware")
    ap.add_argument(
        "--long-replicas", type=int, default=1, help="length_aware: replicas 0..k-1 take long ones"
    )
    ap.add_argument("--chars-per-token", type=float, default=DEFAULT_CHARS_PER_TOKEN)
    ap.add_argument("--log", type=Path, help="request log, JSONL (one line per request)")
    return ap.parse_args(argv)


async def run(a: argparse.Namespace) -> None:
    router = Router(len(a.upstream), a.policy, a.long_threshold_tokens, a.long_replicas, a.chars_per_token)
    log = a.log.open("a", buffering=1 << 16) if a.log else None
    proxy = Proxy(router, a.upstream, log=log)
    server = await serve(proxy, a.host, a.port)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, stop.set)
    print(f"router {a.policy} on http://{a.host}:{a.port} → {', '.join(a.upstream)}", flush=True)
    try:
        await stop.wait()
    finally:
        server.close()
        await proxy.aclose()
        if log:
            log.close()
        print(f"router stopped: {router.stats()}", flush=True)


def main(argv: list[str] | None = None) -> None:
    asyncio.run(run(parse_args(argv)))


if __name__ == "__main__":
    main()

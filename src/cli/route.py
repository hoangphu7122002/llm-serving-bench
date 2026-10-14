"""make route — the replica router: one URL in front of N running engines (G3 2xL4, note 16).

    PYTHONPATH=src python -m cli.route --upstream http://127.0.0.1:30001 --upstream http://127.0.0.1:30002 \\
        --port 8000 --policy least_loaded [--long-threshold-tokens 3000 --long-replicas 1] [--log r.jsonl]

    prefill / decode disaggregation (note 17): --policy pd --roles prefill,decode --bootstrap-ports 8998
    (one upstream per role entry, in order; one bootstrap port per prefill upstream)
    vLLM engines (note 19): add --pd-protocol vllm (NIXL connectors; --bootstrap-ports optional) or
    --pd-protocol vllm-mooncake (MooncakeConnector; --bootstrap-ports = each prefill's
    VLLM_MOONCAKE_BOOTSTRAP_PORT)
    admission control (length_aware, note 16 §9.2): --max-in-flight-long N --max-in-flight-short M
    [--retry-after-s 3]: a request whose group is at its cap gets 503 + Retry-After (no upstream call)

Policies: round_robin · least_loaded · length_aware · prefix_hash · pd (src/gateway/domain.py). The load
generator points at http://<host>:<port> unchanged; streaming passes through. In a capacity run the launcher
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

from gateway.adapters import PD_PROTOCOLS, Proxy, serve
from gateway.domain import (
    DEFAULT_CHARS_PER_TOKEN,
    DEFAULT_RETRY_AFTER_S,
    DEFAULT_STICKY_MARGIN,
    DEFAULT_THRESHOLD,
    POLICIES,
    WITHIN_GROUP,
    Router,
)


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
    ap.add_argument(
        "--within-group", choices=WITHIN_GROUP, default="least_loaded", help="length_aware, n >= 3"
    )
    ap.add_argument("--within-group-margin", type=int, default=DEFAULT_STICKY_MARGIN, help="see above")
    ap.add_argument("--chars-per-token", type=float, default=DEFAULT_CHARS_PER_TOKEN)
    ap.add_argument("--roles", help="pd: comma list, one role (prefill|decode) per --upstream, in order")
    ap.add_argument("--bootstrap-ports", help="pd: comma list, the bootstrap port of each prefill upstream")
    ap.add_argument(
        "--pd-protocol", choices=PD_PROTOCOLS, default="sglang", help="pd: whose request flow (note 17 / 19)"
    )
    ap.add_argument(
        "--fake-transfer",
        action="store_true",
        help="pd (SGLang): send the fake bootstrap host 2.2.2.2, both engines skip the KV transfer",
    )
    ap.add_argument("--prefill-sticky", action="store_true", help="pd: prefill replica by conversation key")
    ap.add_argument("--prefill-sticky-margin", type=int, default=DEFAULT_STICKY_MARGIN, help="pd: see above")
    ap.add_argument("--max-in-flight-long", type=int, help="length_aware admission cap of the long group")
    ap.add_argument("--max-in-flight-short", type=int, help="length_aware admission cap of the short group")
    ap.add_argument(
        "--retry-after-s", type=int, default=DEFAULT_RETRY_AFTER_S, help="Retry-After of a rejected request"
    )
    ap.add_argument("--log", type=Path, help="request log, JSONL (one line per request)")
    return ap.parse_args(argv)


def admit_of(a: argparse.Namespace) -> dict | None:
    """--max-in-flight-long / --max-in-flight-short / --retry-after-s → Router's `admit` (None = off)."""
    caps = {
        k: v
        for k, v in (
            ("max_in_flight_long", a.max_in_flight_long),
            ("max_in_flight_short", a.max_in_flight_short),
        )
        if v is not None
    }
    return caps | {"retry_after_s": a.retry_after_s} if caps else None


def pd_layout(a: argparse.Namespace) -> tuple[list[str] | None, list[int | None] | None]:
    """--roles / --bootstrap-ports → (roles, bootstrap port per upstream: None for a decode upstream)."""
    if not a.roles:
        return None, None
    roles = a.roles.split(",")
    ports = iter(int(x) for x in (a.bootstrap_ports or "").split(",") if x)
    per = [next(ports, None) if r == "prefill" else None for r in roles]
    nixl = getattr(a, "pd_protocol", "sglang") == "vllm"
    if nixl and not a.bootstrap_ports:  # vLLM's NIXL connectors need no bootstrap server
        return roles, per
    if any(p is None for p, r in zip(per, roles, strict=True) if r == "prefill") or next(ports, None):
        raise SystemExit(f"--bootstrap-ports {a.bootstrap_ports!r}: need exactly one per prefill in {roles}")
    return roles, per


async def run(a: argparse.Namespace) -> None:
    roles, ports = pd_layout(a)
    router = Router(
        len(a.upstream),
        a.policy,
        a.long_threshold_tokens,
        a.long_replicas,
        a.chars_per_token,
        roles,
        a.prefill_sticky,
        a.prefill_sticky_margin,
        a.within_group,
        a.within_group_margin,
        admit_of(a),
    )
    log = a.log.open("a", buffering=1 << 16) if a.log else None
    proxy = Proxy(
        router,
        a.upstream,
        log=log,
        bootstrap_ports=ports,
        pd_protocol=a.pd_protocol,
        fake_transfer=a.fake_transfer,
    )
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

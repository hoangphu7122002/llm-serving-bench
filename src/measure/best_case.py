"""Best-case throughput (plan best-case-l4, note 21): short prompts, fixed output length, NO think time.

A closed loop of C clients: each sends its next request the moment the previous one ends. Sweep C. This is the
most favourable load an engine can get (no long prefill, a full decode batch all the time), so its numbers are
an UPPER bound next to the workload-derived capacity runs, and the shape to compare with a public
"tokens/s" claim.
Pure: settings, per-level statistics, the bandwidth ceiling and the report text. The loop itself is
measure/adapters/best_case.py; the command is cli/best_case.py.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from measure.domain.metrics import distribution, tpot, ttft
from shared.types import RequestRecord

DEFAULT_LEVELS = (1, 4, 16, 32, 64, 128)
WEIGHTS_GB = 4.0  # Qwen3-4B in FP8
BANDWIDTH_GBS = 300.0  # NVIDIA L4 memory bandwidth


@dataclass(frozen=True)
class BestCaseSpec:
    levels: tuple[int, ...]
    prompt_tokens: tuple[int, int]  # each request: uniform in [lo, hi]; lo == hi = fixed length
    max_tokens: int
    warmup_s: float
    measure_s: float
    engines: tuple[
        dict, ...
    ]  # {"name", "engine" (preset), "engine_args"}: one run each; a new engine = a new entry

    def engine(self, name: str) -> dict:
        for e in self.engines:
            if e["name"] == name:
                return e
        raise ValueError(f"unknown engine entry {name!r} (known: {[e['name'] for e in self.engines]})")


def parse_spec(raw: dict, quick: bool = False) -> BestCaseSpec:
    """BEST_CASE plan param (JSON) -> spec. quick (dry run): seconds-long levels, C capped at 4."""
    levels = tuple(sorted({int(c) for c in raw.get("concurrency", DEFAULT_LEVELS)}))
    if not levels or levels[0] < 1:
        raise ValueError(f"concurrency must be positive integers, got {raw.get('concurrency')}")
    lo, hi = (int(x) for x in raw.get("prompt_tokens", (100, 200)))
    if not 1 <= lo <= hi:
        raise ValueError(f"prompt_tokens must be [lo, hi] with 1 <= lo <= hi, got {raw.get('prompt_tokens')}")
    engines = tuple(raw.get("engines") or ())
    names = [e.get("name") for e in engines]
    if not engines or None in names or len(set(names)) != len(names):
        raise ValueError("engines: a non-empty list of entries with distinct names")
    for e in engines:
        if "engine" not in e:
            raise ValueError(f"engine entry {e['name']!r} needs `engine` (a configs/engines preset)")
    if quick:
        levels = tuple(c for c in levels if c <= 4) or (levels[0],)
    return BestCaseSpec(
        levels=levels,
        prompt_tokens=(lo, hi),
        max_tokens=int(raw.get("max_tokens", 256)),
        warmup_s=1.0 if quick else float(raw.get("warmup_s", 15)),
        measure_s=3.0 if quick else float(raw.get("measure_s", 60)),
        engines=tuple({"engine_args": {}, **e} for e in engines),
    )


def bandwidth_ceiling_tps(weights_gb: float = WEIGHTS_GB, bandwidth_gbs: float = BANDWIDTH_GBS) -> float:
    """Single-stream decode upper bound: every token reads all weights once (memory-bound)."""
    return bandwidth_gbs / weights_gb


def in_window(r: RequestRecord, start: float, end: float) -> bool:
    return start <= r.t_send < end


def level_stats(
    records: Sequence[RequestRecord], concurrency: int, start: float, end: float, max_tokens: int
) -> dict:
    """One level. Latencies / ok / failed: requests SENT in [start, end). Throughput: output tokens that
    ARRIVED in [start, end) (all requests) / window, so a request cut by the window edge is not lost."""
    window = end - start
    sent = [r for r in records if in_window(r, start, end)]
    ok = [r for r in sent if r.status == "ok" and r.token_times]
    tokens = sum(start <= t < end for r in records if r.status == "ok" for t in r.token_times)
    agg = tokens / window
    ttfts = distribution([ttft(r) for r in ok])
    tpots = distribution([t for t in (tpot(r) for r in ok) if t is not None])
    return {
        "concurrency": concurrency,
        "ok": len(ok),
        "failed": len(sent) - len(ok),
        "short": sum(len(r.token_times) < max_tokens for r in ok),  # engine ignored ignore_eos / min_tokens
        "agg_tps": agg,
        "per_stream_tps": agg / concurrency,  # what each of the C streams gets, TTFT included
        "decode_tps_p50": 1 / tpots.p50 if tpots else None,  # 1 / TPOT p50: the decode rate alone
        "ttft_p50": ttfts.p50 if ttfts else None,
        "ttft_p90": ttfts.p90 if ttfts else None,
        "tpot_p50": tpots.p50 if tpots else None,
        "tpot_p90": tpots.p90 if tpots else None,
        "window_s": window,
    }


def _f(v: float | None, digits: int = 1, scale: float = 1.0) -> str:
    return "-" if v is None else f"{v * scale:.{digits}f}"


def level_table(rows: Sequence[dict]) -> str:
    """Markdown table of one engine's levels (TTFT / TPOT in ms)."""
    head = (
        "| C | agg tok/s | per-stream tok/s | decode tok/s (1/TPOT p50) | TTFT p50 / p90 ms "
        "| TPOT p50 / p90 ms | ok | failed | short |\n|--:|--:|--:|--:|--:|--:|--:|--:|--:|\n"
    )
    body = "".join(
        f"| {r['concurrency']} | {_f(r['agg_tps'])} | {_f(r['per_stream_tps'])} | {_f(r['decode_tps_p50'])} "
        f"| {_f(r['ttft_p50'], 0, 1e3)} / {_f(r['ttft_p90'], 0, 1e3)} "
        f"| {_f(r['tpot_p50'], 1, 1e3)} / {_f(r['tpot_p90'], 1, 1e3)} "
        f"| {r['ok']} | {r['failed']} | {r['short']} |\n"
        for r in rows
    )
    return head + body


def ceiling_line() -> str:
    return (
        f"Bandwidth ceiling (single stream): {WEIGHTS_GB:g} GB FP8 weights / {BANDWIDTH_GBS:g} GB/s "
        f"= ~{bandwidth_ceiling_tps():.0f} tok/s per stream. "
        "Aggregate tok/s above this needs batching (C > 1)."
    )


def report_md(spec: BestCaseSpec, results: dict[str, list[dict]]) -> str:
    """results: engine entry name -> level rows (ascending C)."""
    lo, hi = spec.prompt_tokens
    out = [
        "# Best-case throughput (closed loop, no think time)\n",
        f"Prompts {lo}-{hi} tokens, max_tokens {spec.max_tokens} (ignore_eos), "
        "C clients each re-sending at once; "
        f"{spec.warmup_s:g} s warm-up + {spec.measure_s:g} s measured per level.\n",
        ceiling_line() + "\n",
    ]
    for name, rows in results.items():
        peak = max((r["agg_tps"] for r in rows), default=0.0)
        out.append(f"## {name}  (peak aggregate {peak:.1f} tok/s)\n\n{level_table(rows)}")
    out.append(
        "`short` = successful requests with fewer than max_tokens streamed chunks "
        "(the engine stopped early). "
        "An upper bound: real traffic has longer prompts and think time (note 21).\n"
    )
    return "\n".join(out)

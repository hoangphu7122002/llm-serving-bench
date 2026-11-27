"""Prometheus text format → {series: value} for the few SGLang series plan l40s-box-routing (43b) reads. PURE.

    parse_prom(text, SGLANG_SERIES)   # {"sglang:num_queue_reqs": 7.0, "sglang:queue_time_seconds_sum": …}

Values of one series are summed over its label sets; histogram buckets and comments are dropped; a counter
exported without the `_total` suffix is stored under its `_total` name. The series names are those of
SGLang's --enable-metrics as we know them; for SGLang 0.5.20 they are UNVERIFIED (a series the version does
not export is simply absent: scripts/analysis/routing_compare.py then shows "-").
"""

from __future__ import annotations

SGLANG_SERIES = (
    "sglang:num_queue_reqs",  # gauge: requests in the waiting queue (Little: wait = depth / rate)
    "sglang:num_running_reqs",  # gauge: requests in the running batch
    "sglang:cache_hit_rate",  # gauge: recent prefix-cache hit share
    "sglang:token_usage",  # gauge: KV pool share in use
    "sglang:queue_time_seconds_sum",  # histogram: time in the waiting queue (if exported)
    "sglang:queue_time_seconds_count",
    "sglang:time_to_first_token_seconds_sum",
    "sglang:time_to_first_token_seconds_count",
    "sglang:prompt_tokens_total",  # counter: prompt tokens
    "sglang:cached_tokens_total",  # counter: prompt tokens served from the prefix cache
)


def _name(line: str) -> tuple[str, str]:
    """(series name, rest of the line after the name and its labels)."""
    if "{" in line.split(" ", 1)[0]:  # labels follow the name (their values may hold spaces)
        head, _, rest = line.partition("}")
        return head.split("{", 1)[0], rest
    name, _, rest = line.partition(" ")
    return name, rest


def parse_prom(text: str, keep: tuple[str, ...] | set[str]) -> dict[str, float]:
    """Sample lines of the kept series → {name: value summed over label sets}; unparsable lines skipped."""
    wanted = set(keep)
    out: dict[str, float] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        name, rest = _name(line)
        if name.endswith("_bucket"):
            continue
        if name not in wanted and f"{name}_total" in wanted:
            name = f"{name}_total"
        if name not in wanted:
            continue
        try:
            value = float(rest.split()[0])
        except (ValueError, IndexError):
            continue
        out[name] = out.get(name, 0.0) + value
    return out

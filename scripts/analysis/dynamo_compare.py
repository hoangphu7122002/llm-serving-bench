"""Read plan dynamo-a100 (runbook docs/ops/plans/dynamo-a100.md): attainment per variant and U, and where the time went.

    python scripts/analysis/dynamo_compare.py RUN [--out RUN/report/dynamo-compare.md]
    # RUN = results/runs/<id>_session31a_dynamo-a100 (every validate-<variant>/ inside it)

CPU only, light files only (levels/U=<n>.json, configs/validate-<variant>.yaml, validate-<variant>/dynamo-metrics.jsonl).
Table 1  attainment strict / standard / relaxed per variant and U (same seed 0 stream for every variant), n, failed,
         client lag p99 (above 50 ms the load generator itself adds delay).
Table 2  per variant and U, inside the level's measured window (levels json `window_epoch`), from the /metrics deltas
         (histogram sum / count between the last sample at or before the window start and the last one at or before
         its end): frontend TTFT mean; per worker (agg: gpu0 / gpu1; disagg: decode = gpu0, prefill = gpu1)
         queue wait mean (vllm:request_queue_time_seconds), prefill time mean, waiting requests max (gauge samples
         inside the window), prefix-cache hit share (vllm:prefix_cache_hits / _queries: what the KV router should
         raise); NIXL transfer mean per transfer and GB/s (vllm:nixl_xfer_time_seconds,
         vllm:nixl_bytes_transferred). Queue and transfer stay SEPARATE columns: on 2 x L4 PD failed on the single
         prefill queue while the copy took ~0.03 s (note 18 section 7.2); this table says which one it is here.
A series a version does not export shows "-" (metric names of vLLM 0.31.0 under Dynamo 1.6.0 are UNVERIFIED).
Pure helpers (no I/O): hist_mean, prefix_hit, gauge_max, bracket, level_split, render; tests in
tests/unit/scripts/test_trtllm_l40s_dynamo.py.
"""

# ruff: noqa: E501  (report-printing script: wide table lines)
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import yaml

LEVEL_RE = re.compile(r"U=(\d+)\.json")
TIERS = ("strict", "standard", "relaxed")


def parse_prom(lines: list[str]) -> dict[str, float]:
    """Sample lines → {series name: value summed over its label sets} (buckets dropped). Same rule as
    measure.domain.pd_vllm_matrix.parse_prom (kept local: this script reads files only)."""
    out: dict[str, float] = {}
    for line in lines:
        name_labels, _, rest = line.partition(" ")
        if "}" in line:  # label values may contain spaces: the value follows the closing brace
            name_labels, rest = line.split("}", 1)[0] + "}", line.split("}", 1)[1]
        name = name_labels.split("{", 1)[0]
        if name.endswith("_bucket"):
            continue
        try:
            out[name] = out.get(name, 0.0) + float(rest.split()[0])
        except (ValueError, IndexError):
            continue
    return out


def bracket(samples: list[tuple[float, dict]], t0: float, t1: float) -> tuple[dict, dict] | None:
    """(sample at or before t0, sample at or before t1) of one source's time-ordered samples; None when the
    source has nothing before the window start or the two are the same sample."""
    before = [s for t, s in samples if t <= t0]
    upto = [s for t, s in samples if t <= t1]
    if not before or not upto or before[-1] is upto[-1]:
        return None
    return before[-1], upto[-1]


def hist_mean(a: dict, b: dict, name: str) -> float | None:
    """Mean of a histogram between two samples: Δ<name>_sum / Δ<name>_count; None without new events."""
    dc = b.get(f"{name}_count", 0.0) - a.get(f"{name}_count", 0.0)
    if dc <= 0:
        return None
    return (b.get(f"{name}_sum", 0.0) - a.get(f"{name}_sum", 0.0)) / dc


def prefix_hit(a: dict, b: dict) -> float | None:
    """Share of prompt tokens served from the worker's prefix cache between two samples: Δhits / Δqueries of
    vLLM's counters (exported with or without the `_total` suffix); None without new queries. The KV router's
    whole point is to raise this on the worker it picks."""
    for suffix in ("_total", ""):
        q = b.get(f"vllm:prefix_cache_queries{suffix}", 0.0) - a.get(
            f"vllm:prefix_cache_queries{suffix}", 0.0
        )
        if q > 0:
            h = b.get(f"vllm:prefix_cache_hits{suffix}", 0.0) - a.get(f"vllm:prefix_cache_hits{suffix}", 0.0)
            return h / q
    return None


def gauge_max(samples: list[tuple[float, dict]], name: str, t0: float, t1: float) -> float | None:
    vals = [s[name] for t, s in samples if t0 <= t <= t1 and name in s]
    return max(vals) if vals else None


def level_split(metrics: dict[str, list[tuple[float, dict]]], window: list[float], layout: str) -> dict:
    """Where the time went in one level window: frontend TTFT, per worker queue / prefill / waiting, NIXL."""
    t0, t1 = window
    out: dict = {}
    fe = bracket(metrics.get("frontend", []), t0, t1)
    out["fe_ttft_s"] = hist_mean(*fe, "dynamo_frontend_time_to_first_token_seconds") if fe else None
    roles = {"gpu0": "decode", "gpu1": "prefill"} if layout == "disagg" else {"gpu0": "gpu0", "gpu1": "gpu1"}
    xfer_s = xfer_n = nbytes = 0.0
    for src, role in roles.items():
        br = bracket(metrics.get(src, []), t0, t1)
        w = {
            "queue_s": hist_mean(*br, "vllm:request_queue_time_seconds") if br else None,
            "prefill_s": hist_mean(*br, "vllm:request_prefill_time_seconds") if br else None,
            "waiting_max": gauge_max(metrics.get(src, []), "vllm:num_requests_waiting", t0, t1),
            "prefix_hit": prefix_hit(*br) if br else None,
        }
        if br:
            a, b = br
            xfer_s += b.get("vllm:nixl_xfer_time_seconds_sum", 0.0) - a.get(
                "vllm:nixl_xfer_time_seconds_sum", 0.0
            )
            xfer_n += b.get("vllm:nixl_xfer_time_seconds_count", 0.0) - a.get(
                "vllm:nixl_xfer_time_seconds_count", 0.0
            )
            nbytes += b.get("vllm:nixl_bytes_transferred_sum", 0.0) - a.get(
                "vllm:nixl_bytes_transferred_sum", 0.0
            )
        out[role] = w
    out["nixl_xfer_s"] = xfer_s / xfer_n if xfer_n > 0 else None
    out["nixl_gbps"] = nbytes / xfer_s / 1e9 if xfer_s > 0 and nbytes > 0 else None
    return out


def _f(x: float | None, fmt: str = "{:.3f}") -> str:
    return "-" if x is None else fmt.format(x)


def render(rows: list[dict]) -> str:
    """rows: {variant, layout, router, users, attainment, n, n_failed, lag, split} → Markdown."""
    lines = [
        "# Dynamo on 2 x A100-80GB: aggregated vs disaggregated, KV-aware vs round-robin (plan dynamo-a100)",
        "",
        "Same trace (seed 0), same levels, same SLOs (configs/slo.yaml) for every variant. 1 seed: noise ~ +-0.02-0.05 attainment.",
        "",
        "| variant | layout | router | U | strict | standard | relaxed | n | failed | lag p99 ms |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        att = r["attainment"]
        lines.append(
            f"| {r['variant']} | {r['layout']} | {r['router']} | {r['users']} | "
            + " | ".join(_f(att.get(t)) for t in TIERS)
            + f" | {r['n']} | {r['n_failed']} | {_f(r['lag'], '{:.1f}')} |"
        )
    lines += [
        "",
        "Where the time went, inside each measured window (/metrics deltas; means per request; '-' = series not exported):",
        "",
        "| variant | U | frontend TTFT s | worker | queue wait s | prefill s | waiting max | prefix hit | NIXL s / transfer | NIXL GB/s |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        s = r.get("split") or {}
        for i, role in enumerate(k for k in ("gpu0", "gpu1", "prefill", "decode") if k in s):
            w = s[role]
            lines.append(
                f"| {r['variant'] if i == 0 else ''} | {r['users'] if i == 0 else ''} | {_f(s.get('fe_ttft_s')) if i == 0 else ''} | "
                f"{role} | {_f(w['queue_s'])} | {_f(w['prefill_s'])} | {_f(w['waiting_max'], '{:.0f}')} | "
                f"{_f(w.get('prefix_hit'))} | "
                f"{_f(s.get('nixl_xfer_s'), '{:.4f}') if i == 0 else ''} | {_f(s.get('nixl_gbps'), '{:.1f}') if i == 0 else ''} |"
            )
        if not s:
            lines.append(
                f"| {r['variant']} | {r['users']} | - | (no window_epoch or no metrics) | | | | | | |"
            )
    return "\n".join(lines) + "\n"


def load_metrics(path: Path) -> dict[str, list[tuple[float, dict]]]:
    out: dict[str, list[tuple[float, dict]]] = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if "lines" in rec:
            out.setdefault(rec["src"], []).append((float(rec["t"]), parse_prom(rec["lines"])))
    for v in out.values():
        v.sort(key=lambda x: x[0])
    return out


def collect(run: Path) -> list[dict]:
    rows = []
    for vdir in sorted(run.glob("validate-*")):
        name = vdir.name.removeprefix("validate-")
        cfg_path = run / "configs" / f"{vdir.name}.yaml"
        args = (
            (yaml.safe_load(cfg_path.read_text()) or {}).get("engine_args", {}) if cfg_path.exists() else {}
        )
        layout, router = args.get("layout", "?"), args.get("router", "?")
        metrics = load_metrics(vdir / "dynamo-metrics.jsonl")
        levels = sorted(
            (int(m.group(1)), p)
            for p in (vdir / "levels").glob("U=*.json")
            if (m := LEVEL_RE.fullmatch(p.name))
        )
        for users, p in levels:
            info = json.loads(p.read_text())
            win = info.get("window_epoch")
            rows.append(
                {
                    "variant": name,
                    "layout": layout,
                    "router": router,
                    "users": users,
                    "attainment": info.get("attainment", {}),
                    "n": info.get("n"),
                    "n_failed": info.get("n_failed"),
                    "lag": info.get("client_lag_p99_ms"),
                    "split": level_split(metrics, win, layout) if win and metrics else None,
                }
            )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    text = render(collect(a.run))
    out = a.out or a.run / "report" / "dynamo-compare.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()

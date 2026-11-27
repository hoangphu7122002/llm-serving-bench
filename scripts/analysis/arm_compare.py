"""Compare the engine-args arms of one dynamo-matrix run: attainment, prefix hit, KV pool, TPOT tail.

    python scripts/analysis/arm_compare.py RUN [--arms a,b,c] [--out RUN/report/arm-compare.md]
    # RUN = results/runs/<id>_session41a_l40s-box-trtllm-tail-a (every validate-<arm>/ inside it)

CPU only. The arm-report step runs it on the box (level parquets are there); on the laptop the parquets come
back with `make box ARGS=pull` (light json only after a HF round trip: the TPOT columns then show "-").
Per arm (validate-<arm>/, `--arms` = run order, the first is the base; default: alphabetical):
  KV pool      tokens the engine allocated for its KV cache, from validate-<arm>/server.log: SGLang "KV Cache is
               allocated. dtype: …, #tokens: N", vLLM "GPU KV cache size: N tokens", TensorRT-LLM "… max tokens in
               paged KV cache (N)" (the TRT-LLM line is from its source, not yet seen in one of our logs).
Per arm and U, mean ± sd over the seeds (levels/U=<n>.json = one seed, levels/rep<seed>_U=<n>.json = repeats):
  prefix hit   share of prompt tokens served from the prefix cache (level json `prefix_hit`: the engine's
               cached_tokens; SGLang reports it only with --enable-cache-report, vLLM with
               --enable-prompt-tokens-details)
  attainment   strict / standard / relaxed (configs/slo.yaml) and Δ standard against the base arm
  TPOT tail    from the level parquet, status ok, >= 2 tokens; TPOT = mean gap between tokens (same definition and
               prompt-length bins as scripts/analysis/tpot_tail.py): p50 / p90 ms, share of requests with TPOT
               > 50 ms (the standard tier's limit), and per prompt bin <1k / 1-3k / >=3k the p90 and that share.
Percentiles interpolate linearly between ranks (numpy's default), as measure/metrics.py.
Pure helpers (no I/O): kv_pool, tail_stats, level_key, aggregate, render; tests: tests/unit/scripts/test_arm_compare.py.
"""

# ruff: noqa: E501  (report-printing script: wide table lines)
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from tpot_tail import BUCKETS, TPOT_LIMIT_S  # noqa: E402

TIERS = ("strict", "standard", "relaxed")
LEVEL_RE = re.compile(r"(?:rep(?P<seed>\d+)_)?U=(?P<users>\d+)\.json")
POOL_RES = (  # (pattern, has a dtype group): the LAST match in a log wins (an engine restarted in the same dir)
    (re.compile(r"KV Cache is allocated\. dtype: (?P<dtype>\S+), #tokens: (?P<tokens>\d+)"), True),  # SGLang
    (re.compile(r"GPU KV cache size: (?P<tokens>[\d,]+) tokens"), False),  # vLLM
    (re.compile(r"max tokens in paged KV cache \((?P<tokens>\d+)\)"), False),  # TensorRT-LLM (unverified)
)


def kv_pool(log_text: str) -> dict | None:
    """{tokens, dtype} of the KV pool the engine allocated (module docstring); None when no line matched."""
    best: tuple[int, dict] | None = None
    for rx, has_dtype in POOL_RES:
        for m in rx.finditer(log_text):
            found = {"tokens": int(m["tokens"].replace(",", "")), "dtype": m["dtype"] if has_dtype else None}
            if best is None or m.start() >= best[0]:
                best = (m.start(), found)
    return best[1] if best else None


def _pct(values: list[float], q: float) -> float:
    s = sorted(values)
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (pos - lo) * (s[hi] - s[lo])


def tail_stats(in_tok: list[int], tpot_s: list[float]) -> dict:
    """TPOT tail of one level: n, p50 / p90 ms, share above TPOT_LIMIT_S, and per prompt bin (BUCKETS) n, p90 ms,
    share (None for an empty bin)."""
    if len(in_tok) != len(tpot_s):
        raise ValueError("in_tok and tpot_s differ in length")

    def one(tp: list[float]) -> dict | None:
        if not tp:
            return None
        return {
            "n": len(tp),
            "p90_ms": _pct(tp, 0.9) * 1000,
            "share_slow": sum(t > TPOT_LIMIT_S for t in tp) / len(tp),
        }

    out = one(tpot_s) or {"n": 0, "p90_ms": None, "share_slow": None}
    out["p50_ms"] = _pct(tpot_s, 0.5) * 1000 if tpot_s else None
    out["bins"] = {
        name: one([t for i, t in zip(in_tok, tpot_s, strict=True) if lo <= i < hi])
        for name, lo, hi in BUCKETS
    }
    return out


def level_key(name: str, level: dict) -> tuple[int, int] | None:
    """(users, seed) of a level json file name: U=<n>.json (seed from the json, default 0) or
    rep<seed>_U=<n>.json; None for anything else (confirm_U=…, telemetry files)."""
    m = LEVEL_RE.fullmatch(name)
    if not m:
        return None
    seed = int(m["seed"]) if m["seed"] is not None else int(level.get("seed", 0) or 0)
    return int(m["users"]), seed


def _mean_sd(values: list) -> tuple[float, float] | None:
    v = [x for x in values if x is not None]
    if not v:
        return None
    return statistics.fmean(v), (statistics.stdev(v) if len(v) > 1 else 0.0)


def aggregate(levels: list[dict], arms: list[str] | None = None) -> list[dict]:
    """One row per (arm, U) in run order (`arms` first, any other arm after, alphabetical; U ascending):
    seeds, mean ± sd of every tier, prefix hit, failed requests and the TPOT tail, and Δ standard (mean) against
    the first arm at the same U (None for the base arm itself or a U it lacks)."""
    present = sorted({lv["arm"] for lv in levels})
    order = [a for a in (arms or []) if a in present] + [a for a in present if a not in (arms or [])]
    rows = []
    for arm in order:
        for u in sorted({lv["users"] for lv in levels if lv["arm"] == arm}):
            g = [lv for lv in levels if lv["arm"] == arm and lv["users"] == u]
            tails = [lv["tail"] for lv in g if lv.get("tail")]
            row = {
                "arm": arm,
                "users": u,
                "seeds": len(g),
                "prefix_hit": _mean_sd([lv.get("prefix_hit") for lv in g]),
                "n_failed": _mean_sd([lv.get("n_failed") for lv in g]),
                **{t: _mean_sd([lv["attainment"].get(t) for lv in g]) for t in TIERS},
                "tpot_p50_ms": _mean_sd([t.get("p50_ms") for t in tails]),
                "tpot_p90_ms": _mean_sd([t.get("p90_ms") for t in tails]),
                "share_slow": _mean_sd([t.get("share_slow") for t in tails]),
                "n_tail": sum(t["n"] for t in tails) if tails else None,
                "bins": {
                    name: {
                        "n": sum((t["bins"].get(name) or {}).get("n", 0) for t in tails),
                        "p90_ms": _mean_sd([(t["bins"].get(name) or {}).get("p90_ms") for t in tails]),
                        "share_slow": _mean_sd(
                            [(t["bins"].get(name) or {}).get("share_slow") for t in tails]
                        ),
                    }
                    for name, _, _ in BUCKETS
                },
            }
            rows.append(row)
    base = order[0] if order else None
    base_std = {r["users"]: r["standard"] for r in rows if r["arm"] == base}
    for r in rows:
        b = base_std.get(r["users"])
        r["d_standard"] = (
            r["standard"][0] - b[0]
            if r["arm"] != base and b is not None and r["standard"] is not None
            else None
        )
    return rows


def _ms(v: tuple[float, float] | None, fmt: str = "{:.3f}", scale: float = 1.0) -> str:
    if v is None:
        return "-"
    m, sd = v
    return f"{fmt.format(m * scale)} ± {fmt.format(sd * scale)}"


def render(rows: list[dict], pools: dict[str, dict | None], title: str) -> str:
    """Markdown: KV pool per arm, attainment + prefix hit per arm and U, TPOT tail per arm and U."""
    arms = list(dict.fromkeys(r["arm"] for r in rows)) or list(pools)
    base = arms[0] if arms else "-"
    lines = [
        f"# {title}",
        "",
        f"Arms in run order; base = {base}. mean ± sd over the seeds of each U (sd 0.000 for one seed).",
        "",
        "## KV pool (server.log)",
        "",
        "| arm | KV tokens | KV dtype |",
        "|---|---|---|",
    ]
    for a in arms:
        p = pools.get(a)
        lines.append(f"| {a} | {p['tokens'] if p else '-'} | {(p or {}).get('dtype') or '-'} |")
    lines += [
        "",
        "## Attainment and prefix hit",
        "",
        f"| arm | U | seeds | prefix hit | strict | standard | Δ standard vs {base} | relaxed | failed |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        d = "-" if r["d_standard"] is None else f"{r['d_standard'] * 100:+.1f} pt"
        hit = "-" if r["prefix_hit"] is None else _ms(r["prefix_hit"], "{:.1f}", 100) + " %"
        lines.append(
            f"| {r['arm']} | {r['users']} | {r['seeds']} | {hit} | "
            f"{_ms(r['strict'])} | {_ms(r['standard'])} | {d} | {_ms(r['relaxed'])} | {_ms(r['n_failed'], '{:.0f}')} |"
        )
    names = [name for name, _, _ in BUCKETS]
    limit = f"{TPOT_LIMIT_S * 1000:.0f} ms"
    lines += [
        "",
        f"## TPOT tail (level parquet; '-' = no parquet). share = requests with TPOT > {limit}",
        "",
        "| arm | U | n | TPOT p50 ms | TPOT p90 ms | share | "
        + " | ".join(f"{n} n / p90 ms / share" for n in names)
        + " |",
        "|---|---|---|---|---|---|" + "---|" * len(names),
    ]
    for r in rows:
        cells = []
        for n in names:
            b = r["bins"][n]
            cells.append(
                f"{b['n'] or '-'} / {_ms(b['p90_ms'], '{:.0f}')} / {_ms(b['share_slow'], '{:.2f}')}"
                if b["p90_ms"]
                else "-"
            )
        lines.append(
            f"| {r['arm']} | {r['users']} | {r['n_tail'] if r['n_tail'] is not None else '-'} | "
            f"{_ms(r['tpot_p50_ms'], '{:.0f}')} | {_ms(r['tpot_p90_ms'], '{:.0f}')} | {_ms(r['share_slow'], '{:.3f}')} | "
            + " | ".join(cells)
            + " |"
        )
    return "\n".join(lines) + "\n"


def _tail_from_parquet(path: Path) -> dict | None:
    if not path.exists():
        return None
    from tpot_tail import load

    d = load(str(path))
    return tail_stats(d["in_tok"].to_list(), d["tpot"].to_list())


def collect(run: Path) -> tuple[list[dict], dict[str, dict | None]]:
    """Every level of every validate-<arm>/ of RUN (with its TPOT tail when the parquet is there) and each arm's
    KV pool."""
    levels, pools = [], {}
    for vdir in sorted(run.glob("validate-*")):
        arm = vdir.name.removeprefix("validate-")
        logs = [p for p in [vdir / "server.log", *sorted(vdir.glob("replica*.server.log"))] if p.exists()]
        pools[arm] = next((pool for p in logs if (pool := kv_pool(p.read_text(errors="replace")))), None)
        for p in sorted((vdir / "levels").glob("*U=*.json")):
            lv = json.loads(p.read_text())
            key = level_key(p.name, lv)
            if key is None:
                continue
            users, seed = key
            levels.append(
                {
                    **lv,
                    "arm": arm,
                    "users": users,
                    "seed": seed,
                    "tail": _tail_from_parquet(p.with_suffix(".parquet")),
                }
            )
    return levels, pools


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path, help="run dir with validate-<arm>/ dirs (step dynamo-matrix)")
    ap.add_argument("--arms", default="", help="comma-separated arm names in run order (the first = base)")
    ap.add_argument("--out", type=Path, default=None, help="write the Markdown here (default: print)")
    a = ap.parse_args(argv)
    levels, pools = collect(a.run)
    arms = [x for x in a.arms.split(",") if x.strip()]
    text = render(aggregate(levels, arms), pools, title=f"Arms of {a.run.name}")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

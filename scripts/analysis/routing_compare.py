"""Read plan l40s-box-routing (43b): which router wins on 2 SGLang replicas, and by BALANCE or by REUSE?

    PYTHONPATH=src python scripts/analysis/routing_compare.py RUN [--out RUN/report/routing-compare.md]
    # RUN = results/runs/<id>_session43b_l40s-box-routing (every validate-<arm>/ inside it)

CPU only, light files only: validate-<arm>/levels/{U=<n>.json, U=<n>.parquet, metrics_U=<n>.parquet}.
Table 1  attainment strict / standard / relaxed per arm and U (same seed-0 stream for every arm), n, failed, the
         level's prefix hit (Σ cached / Σ prompt tokens, client side, enable-cache-report).
Table 2  per arm, U and replica, inside the measured window: request share and arrival rate, prefix hit, TTFT p50 /
         p90, standard attainment (from the requests the router tagged with x-router-replica), and from the replica's
         /metrics (measure/prom_io.py): mean queue depth (sglang:num_queue_reqs), queue wait = histogram mean
         (sglang:queue_time_seconds, if this SGLang exports it) else Little's law (depth / arrival rate), the
         engine-side hit (Δ sglang:cached_tokens_total / Δ sglang:prompt_tokens_total).
Table 3  one line per arm and U: BALANCE (max / min request share, queue-wait spread between the replicas) next to
         REUSE (prefix hit over both replicas). Read it: an arm that raises reuse but not standard did not win by reuse.
The SGLang series names for 0.5.20 are UNVERIFIED: a missing series shows "-". The sglang-ca arm (SGLang's own router)
sends no x-router-replica: its request columns stay "-", its /metrics columns do not.
Pure helpers (no I/O): replica_split, metrics_split, queue_wait, balance_reuse, render; tests in
tests/unit/scripts/test_routing_compare.py.
"""

# ruff: noqa: E501  (report-printing script: wide table lines)
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from measure.metrics import meets  # noqa: E402
from shared.config import load_slos  # noqa: E402
from shared.types import SLO, RequestRecord  # noqa: E402

LEVEL_RE = re.compile(r"^U=(\d+)\.json$")
TIERS = ("strict", "standard", "relaxed")


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    v = sorted(values)
    pos = q * (len(v) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (pos - lo) * (v[hi] - v[lo])


def _record(r: dict) -> RequestRecord:
    return RequestRecord(
        t_send=r["t_send"], token_times=tuple(r.get("token_times") or ()), in_tok=r.get("in_tok", 0),
        status=r.get("status", "ok"), klass=r.get("klass", ""),
    )  # fmt: skip


def replica_split(rows: list[dict], standard: SLO, window_s: float) -> dict[int, dict]:
    """Requests of one level window (level parquet rows) → per replica: n, share, rate (req/s), prefix hit (Σ cached /
    Σ prompt tokens over the requests whose engine reported it), cached / in_tok sums, TTFT p50 / p90, standard
    attainment. {} when no request carries a replica (one engine, or SGLang's own router)."""
    tagged = [r for r in rows if r.get("replica", -1) is not None and r.get("replica", -1) >= 0]
    if not tagged:
        return {}
    out: dict[int, dict] = {}
    for i in sorted({r["replica"] for r in tagged}):
        mine = [r for r in tagged if r["replica"] == i]
        seen = [r for r in mine if r.get("cached_tok", -1) >= 0 and r.get("in_tok", 0) > 0]
        cached, in_tok = sum(r["cached_tok"] for r in seen), sum(r["in_tok"] for r in seen)
        recs = [_record(r) for r in mine]
        ttfts = [x.token_times[0] - x.t_send for x in recs if x.status == "ok" and x.token_times]
        out[i] = {
            "n": len(mine),
            "share": len(mine) / len(tagged),
            "rate": len(mine) / window_s if window_s > 0 else None,
            "prefix_hit": cached / in_tok if in_tok else None,
            "cached": cached,
            "in_tok": in_tok,
            "ttft_p50": _pct(ttfts, 0.5),
            "ttft_p90": _pct(ttfts, 0.9),
            "standard": sum(meets(x, standard) for x in recs) / len(recs),
        }
    return out


def _delta(samples: list[tuple[float, float]], t0: float, t1: float) -> float | None:
    """Counter / histogram part between the last sample at or before t0 and the last one at or before t1."""
    before = [v for t, v in samples if t <= t0]
    upto = [v for t, v in samples if t <= t1]
    if not before or not upto:
        return None
    return upto[-1] - before[-1]


def metrics_split(rows: list[dict], window: tuple[float, float]) -> dict[int, dict]:
    """/metrics rows of one level (measure/prom_io.py) → per replica: queue_depth (mean of the gauge samples inside
    the window), queue_hist_s (Δsum / Δcount of sglang:queue_time_seconds), hit_counters (Δcached / Δprompt tokens),
    errors (failed scrapes). None where the series is missing or did not move."""
    t0, t1 = window
    out: dict[int, dict] = {}
    for i in sorted({int(r["replica"]) for r in rows}):
        mine = sorted((r for r in rows if int(r["replica"]) == i), key=lambda r: r["t"])

        def series(name: str, mine=mine) -> list[tuple[float, float]]:
            return [(r["t"], r["value"]) for r in mine if r["series"] == name]

        depth = [v for t, v in series("sglang:num_queue_reqs") if t0 <= t <= t1]
        ds, dc = (_delta(series(f"sglang:queue_time_seconds_{k}"), t0, t1) for k in ("sum", "count"))
        dh, dp = (_delta(series(f"sglang:{k}_tokens_total"), t0, t1) for k in ("cached", "prompt"))
        out[i] = {
            "queue_depth": sum(depth) / len(depth) if depth else None,
            "queue_hist_s": ds / dc if ds is not None and dc else None,
            "hit_counters": dh / dp if dh is not None and dp else None,
            "errors": sum(1 for r in mine if r["series"] == "error"),
        }
    return out


def queue_wait(m: dict, rate: float | None) -> float | None:
    """Mean queue wait of one replica: the engine's histogram when exported, else Little's law L = λW → W = L / λ."""
    if m.get("queue_hist_s") is not None:
        return m["queue_hist_s"]
    if m.get("queue_depth") is None or not rate:
        return None
    return m["queue_depth"] / rate


def balance_reuse(reps: dict[int, dict]) -> dict:
    """BALANCE (max / min request share, max − min queue wait) and REUSE (prefix hit over all replicas) of one level."""
    shares = [r["share"] for r in reps.values() if r.get("share") is not None]
    waits = [r["wait_s"] for r in reps.values() if r.get("wait_s") is not None]
    cached = sum(r.get("cached") or 0 for r in reps.values())
    in_tok = sum(r.get("in_tok") or 0 for r in reps.values())
    return {
        "share_ratio": (max(shares) / min(shares) if min(shares) > 0 else math.inf)
        if len(shares) > 1
        else None,
        "wait_spread_s": max(waits) - min(waits) if len(waits) > 1 else None,
        "prefix_hit": cached / in_tok if in_tok else None,
    }


def _f(x, fmt: str = "{:.3f}") -> str:
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else fmt.format(x)


def render(arms: list[dict]) -> str:
    """arms: [{arm, levels: [{users, attainment, n, n_failed, prefix_hit, replicas: {i: {...}}, balance}]}] → Markdown."""
    lines = ["# Routing arms on 2 SGLang replicas (plan l40s-box-routing, 43b)", "",
             "## 1. Attainment per arm and U", "",
             "| arm | U | strict | standard | relaxed | n | failed | prefix hit |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for a in arms:
        if not a["levels"]:
            lines.append(f"| {a['arm']} | not run | - | - | - | - | - | - |")
        for lv in a["levels"]:
            att = lv.get("attainment") or {}
            lines.append(
                f"| {a['arm']} | {lv['users']} | "
                + " | ".join(_f(att.get(t)) for t in TIERS)
                + f" | {lv.get('n', '-')} | {lv.get('n_failed', '-')} | {_f(lv.get('prefix_hit'))} |"
            )
    lines += ["", "## 2. Per replica (measured window)", "",
              "| arm | U | replica | share | req/s | prefix hit | TTFT p50 | TTFT p90 | standard | queue depth | queue wait s | engine hit | scrape errors |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for a in arms:
        for lv in a["levels"]:
            for i, r in sorted(lv["replicas"].items()):
                lines.append(
                    f"| {a['arm']} | {lv['users']} | {i} | {_f(r.get('share'))} | {_f(r.get('rate'), '{:.2f}')} | "
                    f"{_f(r.get('prefix_hit'))} | {_f(r.get('ttft_p50'))} | {_f(r.get('ttft_p90'))} | "
                    f"{_f(r.get('standard'))} | {_f(r.get('queue_depth'), '{:.1f}')} | {_f(r.get('wait_s'))} | "
                    f"{_f(r.get('hit_counters'))} | {r.get('errors', '-')} |"
                )
    lines += ["", "## 3. Balance vs reuse", "",
              "| arm | U | standard | BALANCE: max/min share | BALANCE: queue-wait spread s | REUSE: prefix hit |",
              "|---|---|---|---|---|---|"]  # fmt: skip
    for a in arms:
        for lv in a["levels"]:
            b = lv["balance"]
            hit = b["prefix_hit"] if b["prefix_hit"] is not None else lv.get("prefix_hit")
            lines.append(
                f"| {a['arm']} | {lv['users']} | {_f((lv.get('attainment') or {}).get('standard'))} | "
                f"{_f(b['share_ratio'])} | {_f(b['wait_spread_s'])} | {_f(hit)} |"
            )
    lines += ["", "Read: an arm whose reuse rises (prefix hit) while standard does not won nothing by reuse; the arm with",
              "the smallest share ratio / queue-wait spread at equal hit wins by balance. '-' = series not exported or",
              "no per-replica tag (sglang-ca: SGLang's router sends no x-router-replica)."]  # fmt: skip
    return "\n".join(lines) + "\n"


def collect(run: Path, standard: SLO | None = None) -> list[dict]:
    """Every validate-<arm>/ of a session dir → render()'s input (reads json + parquet)."""
    import polars as pl

    if standard is None:
        standard = next(s for s in load_slos()[0] if s.name == "standard")
    arms = []
    for d in sorted(run.glob("validate-*")):
        levels = []
        lv_dir = d / "levels"
        for p in sorted(lv_dir.glob("U=*.json")) if lv_dir.is_dir() else []:
            m = LEVEL_RE.match(p.name)
            if not m:
                continue
            info = json.loads(p.read_text())
            u = int(m.group(1))
            window = info.get("window_epoch")
            window_s = float(info.get("window_s") or 0)
            req = lv_dir / f"U={u}.parquet"
            reps = replica_split(pl.read_parquet(req).to_dicts(), standard, window_s) if req.exists() else {}
            met = lv_dir / f"metrics_U={u}.parquet"
            if met.exists() and window:
                for i, m_ in metrics_split(pl.read_parquet(met).to_dicts(), tuple(window)).items():
                    reps.setdefault(i, {}).update(m_)
            tagged = any("share" in r for r in reps.values())
            for r in reps.values():
                if (
                    tagged and "share" not in r
                ):  # a replica the router sent nothing to (its /metrics are known)
                    r.update(n=0, share=0.0, rate=0.0)
                r["wait_s"] = queue_wait(r, r.get("rate"))
            levels.append({**info, "users": u, "replicas": reps, "balance": balance_reuse(reps)})
        arms.append(
            {"arm": d.name.removeprefix("validate-"), "levels": sorted(levels, key=lambda x: x["users"])}
        )
    return arms


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    md = render(collect(a.run))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Read the HiCache experiment (plans one-l4-hicache-radix / one-l4-hicache-64, note 20 §5 item 3) against its prediction.

    python scripts/analysis/hicache_compare.py RADIX_RUN HICACHE_RUN [--prefill-ms 0.2]
    # RUN = results/runs/<id>_session29a_one-l4-hicache-radix, ..._session29b_one-l4-hicache-64

CPU only. Per user count U, over the seeds of each variant (levels/rep<seed>_U=<U>.json of <RUN>/validate):
  prefix hit      mean ± sd of the share of prompt tokens served from the cache (engine's cache report)
  prefill busy    seconds of prefill work per second of window = sum(uncached prompt tokens) x prefill_ms / window_s,
                  read from the level parquet (heavy file: pull it first, `make runs-pull`); without the parquet the
                  column is empty. Same definition as note 20 (0.2 ms per token, no reload cost: PCIe reload was
                  <= 0.03 busy in the simulation, so a larger measured gap is real cost, see the TTFT columns).
  attainment      mean ± sd of the standard and relaxed tiers
Verdict per U (thresholds = half of the prediction, above the ±2-3 point seed noise of note 20 §3):
  supported      hit gain >= +6.5 points AND busy change <= -8 %
  falsified      hit gain < +3 points (the host pool added nothing measurable)
  inconclusive   anything between
Prediction (note 20 §3e, 20 min warm-up, 64 GB write-through, 1 x L4): U 260 hit 22.9 -> 35.8 %, busy -16 %;
U 520 between the 5 min row (15.1 -> 25.4 %, -12 %) and the 60 min row (17.8 -> 36.8 %, -23 %).
Pure helpers (no I/O): aggregate, busy_from_rows, compare, verdict, render; tests: tests/unit/scripts/test_hicache_compare.py.
"""

# ruff: noqa: E501  (report-printing script: wide table lines)
from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

LEVEL_RE = re.compile(r"rep(\d+)_U=(\d+)\.json")
GAIN_SUPPORTED, BUSY_SUPPORTED, GAIN_FALSIFIED = 0.065, -0.08, 0.03
PREFILL_MS = 0.2  # configs/kv_reuse.yaml prefill_s_per_tok = 0.0002


def mean_sd(values: list[float]) -> tuple[float, float, int] | None:
    """(mean, sample sd, n); sd 0.0 for one value; None for no value."""
    v = [x for x in values if x is not None]
    if not v:
        return None
    return statistics.fmean(v), (statistics.stdev(v) if len(v) > 1 else 0.0), len(v)


def busy_from_rows(
    in_tok: list[int], cached_tok: list[int], window_s: float, prefill_ms: float = PREFILL_MS
) -> float:
    """Prefill seconds per window second: uncached prompt tokens x prefill_ms. Requests whose engine did not
    report the cache (cached_tok < 0) count as fully uncached."""
    if window_s <= 0:
        raise ValueError("window_s must be > 0")
    uncached = sum(i - max(c, 0) for i, c in zip(in_tok, cached_tok, strict=True))
    return uncached * prefill_ms / 1000.0 / window_s


def aggregate(levels: list[dict]) -> dict[int, dict]:
    """U -> {hit, busy, standard, relaxed, n_requests} each (mean, sd, n) over the seeds. levels = level jsons,
    optionally with a `busy` key (see load_run)."""
    out: dict[int, dict] = {}
    for u in sorted({lv["users"] for lv in levels}):
        group = [lv for lv in levels if lv["users"] == u]
        out[u] = {
            "hit": mean_sd([lv.get("prefix_hit") for lv in group]),
            "busy": mean_sd([lv.get("busy") for lv in group]),
            "standard": mean_sd([lv["attainment"].get("standard") for lv in group]),
            "relaxed": mean_sd([lv["attainment"].get("relaxed") for lv in group]),
            "n_requests": mean_sd([lv.get("n") for lv in group]),
            "seeds": len(group),
        }
    return out


def verdict(hit_gain: float | None, busy_change: float | None) -> str:
    """supported | falsified | inconclusive (module docstring). hit_gain in share points (0.13 = +13 points),
    busy_change as a fraction (-0.16 = -16 %), None = not measured."""
    if hit_gain is None:
        return "no data"
    if hit_gain < GAIN_FALSIFIED:
        return "falsified"
    if hit_gain >= GAIN_SUPPORTED and busy_change is not None and busy_change <= BUSY_SUPPORTED:
        return "supported"
    return "inconclusive"


def compare(radix: dict[int, dict], hicache: dict[int, dict]) -> list[dict]:
    """One row per U present in both variants: the two aggregates, the gains and the verdict."""
    rows = []
    for u in sorted(set(radix) & set(hicache)):
        a, b = radix[u], hicache[u]
        gain = b["hit"][0] - a["hit"][0] if a["hit"] and b["hit"] else None
        busy = b["busy"][0] / a["busy"][0] - 1 if a["busy"] and b["busy"] and a["busy"][0] > 0 else None
        rows.append(
            {
                "users": u,
                "radix": a,
                "hicache": b,
                "hit_gain": gain,
                "busy_change": busy,
                "verdict": verdict(gain, busy),
            }
        )
    return rows


def _ms(v: tuple[float, float, int] | None, pct: bool = False, digits: int = 3) -> str:
    if v is None:
        return "-"
    m, sd, _ = v
    return f"{m * 100:.1f} ± {sd * 100:.1f} %" if pct else f"{m:.{digits}f} ± {sd:.{digits}f}"


def render(rows: list[dict]) -> str:
    """Markdown tables: hit and busy, attainment, verdict."""
    lines = [
        "| U | variant | seeds | prefix hit | prefill busy | standard | relaxed |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        for name in ("radix", "hicache"):
            a = r[name]
            lines.append(
                f"| {r['users']} | {name} | {a['seeds']} | {_ms(a['hit'], pct=True)} | {_ms(a['busy'])} | "
                f"{_ms(a['standard'])} | {_ms(a['relaxed'])} |"
            )
    lines += ["", "| U | hit gain (points) | busy change | verdict |", "|---|---|---|---|"]
    for r in rows:
        g = "-" if r["hit_gain"] is None else f"{r['hit_gain'] * 100:+.1f}"
        b = "-" if r["busy_change"] is None else f"{r['busy_change'] * 100:+.0f} %"
        lines.append(f"| {r['users']} | {g} | {b} | {r['verdict']} |")
    return "\n".join(lines) + "\n"


def load_run(run: Path, prefill_ms: float = PREFILL_MS) -> list[dict]:
    """The repeat levels of <run>/validate/levels, each with `busy` when its parquet is there (needs polars)."""
    levels_dir = run / "validate" / "levels"
    out = []
    for p in sorted(levels_dir.glob("rep*_U=*.json")):
        if not LEVEL_RE.fullmatch(p.name):
            continue
        lv = json.loads(p.read_text())
        pq = p.with_suffix(".parquet")
        if pq.exists():
            import polars as pl

            df = pl.read_parquet(pq, columns=["in_tok", "cached_tok"])
            lv["busy"] = busy_from_rows(
                df["in_tok"].to_list(), df["cached_tok"].to_list(), lv["window_s"], prefill_ms
            )
        out.append(lv)
    if not out:
        raise SystemExit(f"{levels_dir}: no rep*_U=*.json levels (run not pulled, or not a repeats run)")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("radix", type=Path, help="run dir of plan one-l4-hicache-radix")
    ap.add_argument("hicache", type=Path, help="run dir of plan one-l4-hicache-64")
    ap.add_argument(
        "--prefill-ms",
        type=float,
        default=PREFILL_MS,
        help="prefill cost per uncached token (default %(default)s)",
    )
    a = ap.parse_args(argv)
    rows = compare(aggregate(load_run(a.radix, a.prefill_ms)), aggregate(load_run(a.hicache, a.prefill_ms)))
    print(render(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

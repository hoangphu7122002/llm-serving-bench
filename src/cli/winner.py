"""Pick the winning engine variant of a probe run.

    PYTHONPATH=src python -m cli.winner results/<probe run>   (make winner RUN=results/<probe run>)

Reads <run>/probe.parquet, prints the ranking (score = largest C with p90 TTFT <= 1000 ms, TPOT <= 50 ms)
and writes <run>/winner.json: {variant, engine_flags, engine_cmd, score, reason, ranking, limits, only}.
--only a,b,c ranks only those variants (session 4: the ones whose quantization passed the quality gate).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import polars as pl
import yaml

from measure.domain.winner import TPOT_P90_LIMIT_MS, TTFT_P90_LIMIT_MS, Level, rank, reason


def _min_requests(run_dir: Path) -> int:
    """The probe's own `min_requests` (config.resolved.yaml): levels below it are too noisy to score."""
    cfg = run_dir / "config.resolved.yaml"
    if not cfg.exists():
        return 0
    return int(((yaml.safe_load(cfg.read_text()) or {}).get("probe") or {}).get("min_requests", 0))


def pick(
    run_dir: Path,
    ttft_ms: float = TTFT_P90_LIMIT_MS,
    tpot_ms: float = TPOT_P90_LIMIT_MS,
    only: list[str] | None = None,
) -> dict:
    df = pl.read_parquet(run_dir / "probe.parquet")
    if only is not None:
        df = df.filter(pl.col("variant").is_in(only))
    min_requests = _min_requests(run_dir)
    levels = [
        Level(
            r["variant"],
            r["concurrency"],
            r["ttft_p90_ms"],
            r["tpot_p90_ms"],
            r.get("engine_cmd") or "",
            att_standard=r.get("att_standard"),
            failed=r.get("status", "ok") != "ok",
            n=r.get("n"),
        )
        for r in df.to_dicts()
    ]
    ranking = rank(levels, ttft_ms, tpot_ms, min_requests)
    if not ranking:
        raise SystemExit(f"no rows in {run_dir / 'probe.parquet'}" + (f" for {only}" if only else ""))
    w = ranking[0]
    cmd = next(lv.engine_cmd for lv in levels if lv.variant == w.variant)
    out = {
        "variant": w.variant,
        "engine_flags": w.engine_flags,
        "engine_cmd": cmd,
        "score": w.score,
        "reason": reason(ranking),
        "ranking": [dataclasses.asdict(r) for r in ranking],
        "limits": {"ttft_p90_ms": ttft_ms, "tpot_p90_ms": tpot_ms, "min_requests": min_requests},
        "only": only,
    }
    (run_dir / "winner.json").write_text(json.dumps(out, indent=2))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path, help="probe run directory (contains probe.parquet)")
    ap.add_argument("--ttft-p90-ms", type=float, default=TTFT_P90_LIMIT_MS)
    ap.add_argument("--tpot-p90-ms", type=float, default=TPOT_P90_LIMIT_MS)
    ap.add_argument("--only", help="comma-separated variants to rank (default: all)")
    a = ap.parse_args()
    only = [v for v in a.only.split(",") if v] if a.only is not None else None
    out = pick(a.run, a.ttft_p90_ms, a.tpot_p90_ms, only)
    table = pl.DataFrame(
        [{k: (" ".join(v) if k == "engine_flags" else v) for k, v in r.items()} for r in out["ranking"]]
    )
    with pl.Config(tbl_rows=100, tbl_cols=20, tbl_width_chars=200, fmt_str_lengths=80):
        print(table)
    print(f"winner: {out['variant']} (score C={out['score']}) — {out['reason']}")
    print(a.run / "winner.json")


if __name__ == "__main__":
    main()

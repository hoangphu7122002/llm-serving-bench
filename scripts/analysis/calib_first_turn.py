"""Refit the 0.197 ms/token prefill calibration of run 8a on first turns only (CHANGELOG step 198, note 12 section 4).

    uv run --with pandas --with pyarrow --with pyyaml python scripts/analysis/calib_first_turn.py --l4 <8a run dir> \
        [--l4-vllm <8b run dir>] [--out results/analysis/predict/calibration-first-turn.txt]

CPU only. Same selection as `predict_vs_measured.py` section A (requests that met an idle server: status ok, nothing in
flight at send, every level U=*.parquet of the run; slope of TTFT over prompt tokens through the origin), then split by
the `turn` column of the request files (0 = first turn of a conversation, nothing of it in the radix cache yet).
The level parquet of 8a is not in git: download runs/20261011-1753_session8a_validate-u-chunk256/validate/levels/U=*.parquet
from the HF runs repo and point --l4 at the run folder. With --l4-vllm (run 8b, also HF only) the script reruns the
calibrated Little model and the simulator of section D at both slopes (same pool, seeds and search; about 20 s).
"""

# ruff: noqa: E501  (report-printing script: wide table lines)
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from cost_fit import MEAN_IN_TOK, MEAN_OUT_TOK, NOTE12_IDLE_TPOT_MS, ceiling  # noqa: E402
from predict_vs_measured import (  # noqa: E402
    calibrate,
    capacity_users,
    fmt_u,
    load_gpu,
    load_run,
    models,
    paper_users,
    pool_of,
)

from predict.domain.calibration import prefill_eff_from_slope, slope_through_origin  # noqa: E402
from predict.domain.capacity import prefill_s  # noqa: E402


def slope_row(name: str, e: pd.DataFrame) -> str:
    """n, slope ms/token, mean prompt, and the prefill-only ceiling of note 43 at that slope (edge 225, as cost_fit.py)."""
    s = slope_through_origin(e.in_tok.tolist(), e.ttft.tolist()) * 1e3
    turn_s = (s * MEAN_IN_TOK + (MEAN_OUT_TOK - 1) * NOTE12_IDLE_TPOT_MS) / 1000
    c = ceiling(s, turn_s, edge=225)
    return f"{name:28} | {len(e):>4} | {s:.4f} | {e.in_tok.mean():>11.0f} | {c['users']:>13,.0f} | {c['busy_at_edge']:.0%}"


def sensitivity(l4: dict, l4_vllm: dict, e: pd.DataFrame) -> list[str]:
    """Paper model and simulator of predict_vs_measured.py section D/E with the pooled and the first-turn prefill slope.

    Same workload pool (8a + 8b lengths), seeds and search as section D; only the prefill efficiency changes.
    """
    _, eff, ovh = calibrate(l4)
    _, fp8 = models()
    pool = pool_of(l4, l4_vllm)
    in_tok = round(sum(i for _, i, _ in pool) / len(pool))
    out_tok = round(sum(o for _, _, o in pool) / len(pool))
    first = e[e.turn == 0]
    s_first = slope_through_origin(first.in_tok.tolist(), first.ttft.tolist())
    eff_first = prefill_eff_from_slope(fp8, load_gpu("L4"), s_first)
    out = [
        "",
        "# sensitivity: predict_vs_measured.py section D (standard tier) at the pooled and the first-turn slope",
        f"# workload pool 8a + 8b: mean prompt {in_tok}, mean answer {out_tok}; decode overhead {ovh * 1e3:.1f} ms both rows",
        "prefill slope | eff | L4 calibrated Little | L4 simulator | L40S calibrated Little | L40S simulator"
        " | L40S prefill ms/tok predicted (measured 9a 0.0634)",
    ]
    for name, ef in (("pooled 0.197", eff), (f"first turns {s_first * 1e3:.3f}", eff_first)):
        g4, g40 = load_gpu("L4").calibrated(ef, ovh), load_gpu("L40S").calibrated(ef, ovh)
        out.append(
            f"{name} | {ef:.3f} | {paper_users(fp8, g4, 'standard', in_tok, out_tok):,.0f}"
            f" | {fmt_u(capacity_users(fp8, g4, pool, 'standard'))}"
            f" | {paper_users(fp8, g40, 'standard', in_tok, out_tok):,.0f}"
            f" | {fmt_u(capacity_users(fp8, g40, pool, 'standard'))}"
            f" | {prefill_s(fp8, g40, 10_000) / 10:.4f} ({100 * (prefill_s(fp8, g40, 10_000) / 10 / 0.0634 - 1):+.0f} %)"
        )
    out.append(
        "the L40S measured slope (9a) is itself a pooled idle-request slope; its turn mix was not split here."
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--l4", type=Path, required=True, help="run 8a folder holding validate/levels/U=*.parquet"
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "results/analysis/predict/calibration-first-turn.txt",
    )
    ap.add_argument(
        "--l4-vllm",
        type=Path,
        help="run 8b folder: with it, also rerun the paper model and simulator at both slopes (slow, minutes)",
    )
    a = ap.parse_args()
    levels = load_run(a.l4)
    e = pd.concat([d[d.inflight == 0] for d in levels.values()])
    lines = [
        "# calib_first_turn.py: TTFT-per-token slope (through the origin) of run 8a requests that met an idle server",
        f"# levels U = {', '.join(map(str, sorted(levels)))}; selection as predict_vs_measured.py section A; split by turn",
        "subset                       |    n | ms/token | mean in_tok | ceiling users | prefill busy at 225",
        slope_row("all idle (note 12, 0.197)", e),
        slope_row("first turns (turn == 0)", e[e.turn == 0]),
        slope_row("later turns (turn > 0)", e[e.turn > 0]),
        "ceiling = cost_fit.ceiling (note 43 section 5): mean prompt 2004 tok, 95 x 21.6 ms decode, think 351.5 s.",
        "later turns reuse the conversation history from the radix cache, so their slope is not a prefill speed.",
    ]
    if a.l4_vllm:
        lines += sensitivity(levels, load_run(a.l4_vllm), e)
    text = "\n".join(lines) + "\n"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()

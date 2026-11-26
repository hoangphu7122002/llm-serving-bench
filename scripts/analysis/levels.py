"""Pure helpers (numpy only) for the validate-u level analysis (l4_knee.py); tests: tests/unit/scripts."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import yaml

SLO = yaml.safe_load((Path(__file__).resolve().parents[2] / "configs" / "slo.yaml").read_text())["tiers"]
IN_EDGES = [1000, 2000, 4000]
IN_LABELS = ["<1k", "1-2k", "2-4k", ">=4k"]


def level_users(name: str) -> int | None:
    """U from a level file name: 'U=150.parquet' -> 150; gpu_/answers/other files -> None."""
    m = re.fullmatch(r"U=(\d+)\.parquet", name)
    return int(m.group(1)) if m else None


def ttft_limit(klass: str, tier: str) -> float:
    t = SLO[tier]
    return t.get("ttft_by_class", {}).get(klass, t["ttft_s"])


def tpot_limit(tier: str) -> float:
    return SLO[tier]["tpot_s"]


def tpot(token_times: list[float]) -> float:
    """Mean gap between tokens after the first; NaN for a single-token answer (cannot miss TPOT)."""
    return (
        (token_times[-1] - token_times[0]) / (len(token_times) - 1) if len(token_times) > 1 else float("nan")
    )


def in_tok_bucket(in_tok: int) -> str:
    return IN_LABELS[int(np.searchsorted(IN_EDGES, in_tok, side="right"))]


def in_flight_at_send(t_send: np.ndarray, t_end: np.ndarray) -> np.ndarray:
    """Other requests sent earlier (or at the same time) and not finished when each request is sent."""
    started = np.searchsorted(np.sort(t_send), t_send, side="right")  # counts itself
    ended = np.searchsorted(np.sort(t_end), t_send, side="right")
    return started - ended - 1


def in_prefill_at_send(
    t_send: np.ndarray, t_first: np.ndarray, in_tok: np.ndarray, min_tok: int = 0
) -> np.ndarray:
    """Others with in_tok >= min_tok sent earlier whose first token has not arrived yet (prefill pending)."""
    out = np.zeros(len(t_send), dtype=int)
    for i, t in enumerate(t_send):
        m = (t_send <= t) & (t_first > t) & (in_tok >= min_tok)
        m[i] = False
        out[i] = int(m.sum())
    return out


def tokens_in_window(token_times: list[list[float]], t0: float, t1: float) -> int:
    return sum(sum(t0 <= x <= t1 for x in tt) for tt in token_times)

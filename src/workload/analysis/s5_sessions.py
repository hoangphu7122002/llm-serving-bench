"""F3 step 5 — BurstGPT conversation sessions: turn numbering and reusable prefix (pure, numpy only).

A chat client re-sends the whole history each turn, so turn k's prompt ≈ prompt(k-1) + output(k-1) + new text.
The part repeated from the previous turn is what a prefix cache can skip (upper bound: assumes the previous
output is kept verbatim in the history and the cache still holds it).
"""

from __future__ import annotations

import numpy as np


def session_turns(session_ids: np.ndarray, ts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Order requests inside each session by time.

    Returns (order, turn): `order` sorts rows by (session, ts), stable on ties; `turn` is the 1-based turn
    number of each *sorted* row. Reusable by step 6 (think time) — same ordering, same turn numbers.
    """
    codes = np.unique(session_ids, return_inverse=True)[1].ravel()
    order = np.lexsort((ts, codes))
    sc = codes[order]
    start = np.r_[True, sc[1:] != sc[:-1]]
    first = np.maximum.accumulate(np.where(start, np.arange(len(sc)), 0))
    return order, np.arange(len(sc)) - first + 1


def reusable_tokens(turn: np.ndarray, in_tok: np.ndarray, out_tok: np.ndarray) -> np.ndarray:
    """Prompt tokens repeated from the previous turn, rows already sorted by (session, ts).

    Turn 1 reuses nothing; turn k reuses min(in[k-1] + out[k-1], in[k]) (cannot exceed the prompt itself).
    """
    prev = np.r_[0, in_tok[:-1] + out_tok[:-1]]
    return np.where(turn > 1, np.minimum(prev, in_tok), 0)


def reusable_share(reusable: np.ndarray, in_tok: np.ndarray) -> float:
    """Σ reusable ÷ Σ prompt tokens."""
    total = in_tok.sum()
    return float(reusable.sum() / total) if total else 0.0

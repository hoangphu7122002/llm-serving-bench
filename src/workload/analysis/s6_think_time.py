"""F3 step 6 — think time Z between a response and the user's next turn (pure, numpy only).

Z = ts[next] − (ts + elapsed_s): the user waits for the answer (elapsed_s), then reads / types for Z.
Negative Z = overlapping requests (not a think time). Z > 1 h = the user came back later (a new visit).
"""

from __future__ import annotations

import numpy as np

MAX_GAP_S = 3600.0
# turn buckets of the *next* turn, for "does the user think longer later in the chat?"
BUCKETS = (("turn_2", 2, 2), ("turn_3-5", 3, 5), ("turn_6+", 6, 10**9))


def think_times(turn: np.ndarray, ts: np.ndarray, elapsed_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Z for every consecutive pair inside a session. Rows must be sorted by (session, ts) with 1-based `turn`
    (see s5_sessions.domain.session_turns). Returns (z, turn of the next request)."""
    nxt = turn[1:] > 1  # the next row continues the same session
    z = ts[1:] - (ts[:-1] + elapsed_s[:-1])
    return z[nxt], turn[1:][nxt]


def keep_mask(z: np.ndarray, max_gap_s: float = MAX_GAP_S) -> np.ndarray:
    """True for real think times: 0 ≤ Z ≤ max_gap_s."""
    return (z >= 0) & (z <= max_gap_s)


def summarize(z: np.ndarray, max_gap_s: float = MAX_GAP_S) -> dict[str, float]:
    """Counts, dropped shares and median / p90 / mean of the kept Z (nan if nothing is kept)."""
    ok = keep_mask(z, max_gap_s)
    kept = z[ok]
    n = len(z)
    neg, gap = int((z < 0).sum()), int((z > max_gap_s).sum())
    stat = (lambda f: float(f(kept))) if len(kept) else (lambda f: float("nan"))
    return {
        "pairs": n,
        "kept": len(kept),
        "dropped_negative": neg,
        "dropped_gap": gap,
        "dropped_share": (neg + gap) / n if n else 0.0,
        "z_median_s": stat(np.median),
        "z_p90_s": stat(lambda k: np.quantile(k, 0.9)),
        "z_mean_s": stat(np.mean),
    }

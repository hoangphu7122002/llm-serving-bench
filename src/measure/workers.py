"""Multi-process load generator, the pure part: which worker runs which user, when the window ends, merging.

One asyncio process (one core) runs late at high U on a busy machine (4 x L4: 4 engines + router + client
in one container, note 16 §9.4). With `workers: K` the U users are split over K processes: user i → worker
i % K. Each user keeps its own seed-derived random stream (measure/domain/users.py), so K = 1 and K = 4 draw
the SAME users; only the process that sends them changes. The process side is measure/adapters/workers.py.
"""

from __future__ import annotations

from collections.abc import Sequence

from shared.types import RequestRecord


def split_users(n_users: int, k: int) -> list[list[int]]:
    """User ids of each of the k workers: user i → worker i % k (round robin keeps the loads equal).
    A worker gets no users when k > n_users: it is left out (never an empty process)."""
    if k < 1:
        raise ValueError(f"workers must be >= 1, got {k}")
    parts = [list(range(w, n_users, k)) for w in range(k)]
    return [p for p in parts if p]


def window_done(
    now: float, window_start: float, measure_s: float, cap_s: float, in_window: int, min_requests: int
) -> bool:
    """Has the measurement window ended? The same rule as run_users: at least measure_s, extended until
    min_requests were sent in it, but never beyond cap_s (all times in perf_counter seconds)."""
    if now < window_start + measure_s:
        return False
    return in_window >= min_requests or now - window_start >= cap_s


def merge_parts(
    parts: Sequence[dict], window_start: float, window_end: float
) -> tuple[list[RequestRecord], dict]:
    """Merge the workers' outputs ({all_records, client_lag}) into one level, as if one process ran it:
    → (records sent in the window, stats {window_s, window_start, window_end, all_records, client_lag}).
    Records are ordered by send time (then user, turn); client lag pools every worker's samples, so its p99
    / max are over ALL workers."""
    every = sorted((r for p in parts for r in p["all_records"]), key=lambda r: (r.t_send, r.user, r.turn))
    stats = {
        "window_s": window_end - window_start,
        "window_start": window_start,
        "window_end": window_end,
        "all_records": every,
        "client_lag": [x for p in parts for x in p.get("client_lag", [])],
        # tick times of those samples, same order (a part without them adds none: pairs may then be short)
        "client_lag_t": [t for p in parts for t in p.get("client_lag_t", [])],
    }
    return [r for r in every if window_start <= r.t_send < window_end], stats

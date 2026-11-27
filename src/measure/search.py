"""Capacity search over the number of concurrent users U.

Assumes attainment falls as U grows. Doubles U until a tier fails, then binary-searches the gap.
Every measured load level is cached and reused by all SLO tiers (each measurement costs GPU minutes).

Optional (all off by default): `known` pre-fills the cache with levels measured in an EARLIER run (never
measured again, listed in `reused`); probe_below=False: a failing `start` ends the tier at 0 with
bracket {pass: None, fail: start} instead of halving below it (start/2, /4, … until a pass) and bisecting
(note 16 §9.1: ~10 min lost when the start was simply too high; note 28); `measure` may raise SearchStop (no time left): the search ends cleanly
and `bracket` says, per tier, the largest passing U and the smallest failing U seen so far.
"""

from __future__ import annotations

import time
from collections.abc import Callable

Measure = Callable[[int], dict[str, float]]  # U → {tier: SLO attainment}


class SearchStop(Exception):
    """Raised by a measure callback that must not start another level (e.g. the session deadline is near)."""


class CapacitySearch:
    def __init__(
        self,
        measure: Measure,
        pass_ratio: float,
        start: int = 8,
        max_users: int = 1024,
        rel_tol: float = 0.05,
        known: dict[int, dict[str, float]] | None = None,
        probe_below: bool = True,
    ):
        self._measure = measure
        self.rel_tol = rel_tol  # stop bisecting when the gap is within this fraction of the passing U
        self.pass_ratio = pass_ratio
        self.start = start
        self.max_users_cap = max_users
        self.probe_below = probe_below
        self.results: dict[int, dict[str, float]] = {}  # U → attainment per tier (resumable input/output)
        self.known = {int(u): dict(a) for u, a in (known or {}).items()}  # levels of an earlier run
        self.results.update(self.known)
        self.bracket: dict[
            str, dict[str, int | None]
        ] = {}  # tier → {"pass": U_lo | None, "fail": U_hi | None}

    @property
    def reused(self) -> list[int]:
        """Known levels of the earlier run (a stopped search may not have needed all of them)."""
        return sorted(self.known)

    def _mark(self, tier: str, lo: int, hi: int | None) -> None:
        self.bracket[tier] = {"pass": lo or None, "fail": hi}

    def bracket_from_results(self, tier: str) -> dict[str, int | None]:
        """Bracket of a tier read off the cached levels (a tier the search never reached): the largest
        passing U below the smallest failing one, and that failing U."""
        failing = [u for u, a in self.results.items() if a[tier] < self.pass_ratio]
        hi = min(failing, default=None)
        passing = [
            u for u, a in self.results.items() if a[tier] >= self.pass_ratio and (hi is None or u < hi)
        ]
        return {"pass": max(passing, default=None), "fail": hi}

    def search(self, tiers: list[str]) -> tuple[dict[str, int], str | None]:
        """max_users of each tier, stopping at the first SearchStop → ({tier: U} finished, reason | None).
        `bracket` has every given tier afterwards (a stopped one as it stood)."""
        found: dict[str, int] = {}
        reason = None
        for tier in tiers:
            try:
                found[tier] = self.max_users(tier)
            except SearchStop as stop:
                reason = str(stop) or "stopped"
                break
        for tier in tiers:
            if tier not in found and tier not in self.bracket:
                self.bracket[tier] = self.bracket_from_results(tier)
        return found, reason

    def _passes(self, users: int, tier: str) -> bool:
        if users not in self.results:
            self.results[users] = self._measure(users)
        return self.results[users][tier] >= self.pass_ratio

    def max_users(self, tier: str) -> int:
        """Largest passing U found, within rel_tol below the true capacity (exact for small U)."""
        lo, hi = 0, None  # lo passes (0 trivially), hi fails
        self._mark(tier, lo, hi)
        u = min(self.start, self.max_users_cap)
        while hi is None:
            if self._passes(u, tier):
                lo = u
                self._mark(tier, lo, hi)
                if u == self.max_users_cap:
                    return u
                u = min(u * 2, self.max_users_cap)
            else:
                hi = u
                self._mark(tier, lo, hi)
        if lo == 0 and hi > 1 and not self.probe_below:  # the start failed: capacity < start, no search below
            return 0
        if lo == 0 and hi > 1:  # the start already failed: search below it
            below = [k for k, a in self.known.items() if k < hi and a[tier] >= self.pass_ratio]
            if below:  # a passing level of the earlier run is as good as probing U = 1 (and costs nothing)
                lo = max(below)
            else:  # halve from the start (not U = 1: one user may send nothing in a window, 40c)
                u = hi // 2
                while u >= 1 and not self._passes(u, tier):
                    hi, u = u, u // 2
                    self._mark(tier, 0, hi)
                if u < 1:
                    return 0
                lo = u
            self._mark(tier, lo, hi)
        while hi - lo > max(1, int(lo * self.rel_tol)):
            mid = (lo + hi) // 2
            if self._passes(mid, tier):
                lo = mid
            else:
                hi = mid
            self._mark(tier, lo, hi)
        return lo


def level_estimate_s(cfg: dict) -> float:
    """Conservative wall time of one NEW level: warm-up + window + drain / bookkeeping (+150 s)."""
    return cfg.get("measure_s", 120) + max(cfg.get("warmup_s", 30), 30) + 150


def stop_before_deadline(
    measure: Measure,
    deadline: float | None,
    margin_s: float,
    level_s: float,
    is_new: Callable[[int], bool] = lambda users: True,
    clock: Callable[[], float] = time.time,
) -> Measure:
    """`measure` that raises SearchStop when a NEW level (not already on disk: `is_new`) would not end
    `margin_s` before `deadline` (epoch s; None = no deadline). Cached levels cost nothing and always pass."""

    def guarded(users: int) -> dict[str, float]:
        if deadline is not None and is_new(users) and clock() + level_s > deadline - margin_s:
            left = max(0.0, deadline - margin_s - clock())
            raise SearchStop(f"deadline: {left / 60:.0f} min left, a level needs ~{level_s / 60:.0f}")
        return measure(users)

    return guarded

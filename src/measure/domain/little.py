"""Little's law: from a closed-loop capacity (C requests in flight, no think time) to users.

C requests in flight, each taking R seconds, is a throughput of C/R requests/s. A real user sends one request
every R + Z seconds (Z = think time), so the same throughput feeds U = C·(R + Z)/R users. Pure arithmetic.
"""

from __future__ import annotations

from dataclasses import dataclass


def users_by_little(c: float, r_s: float, z_s: float) -> float:
    """U = C·(R + Z)/R. Zero when nothing passes (C = 0); R must be positive otherwise."""
    if c <= 0:
        return 0.0
    if r_s <= 0:
        raise ValueError(f"mean response time must be > 0, got {r_s}")
    return c * (r_s + z_s) / r_s


@dataclass(frozen=True)
class CapacityRow:
    """One SLO tier: the largest passing concurrency, its mean E2E latency, and users at two think times."""

    tier: str
    c_max: int
    r_mean_s: float | None  # mean E2E at c_max; None when c_max = 0
    users_mean_z: float  # with Z̄ = mean think time (what Little's law needs)
    users_median_z: float  # sensitivity: the same with the median think time


def capacity_rows(
    c_max: dict[str, int], r_mean_s: dict[str, float | None], z_mean_s: float, z_median_s: float
) -> list[CapacityRow]:
    rows = []
    for tier, c in c_max.items():
        r = r_mean_s.get(tier)
        if c <= 0 or r is None:
            rows.append(CapacityRow(tier, 0, None, 0.0, 0.0))
        else:
            rows.append(
                CapacityRow(tier, c, r, users_by_little(c, r, z_mean_s), users_by_little(c, r, z_median_s))
            )
    return rows

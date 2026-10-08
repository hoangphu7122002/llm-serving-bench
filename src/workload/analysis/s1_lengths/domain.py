"""F3 step 1 — request-length distributions: what we report and on which axis (pure, no data access)."""

from __future__ import annotations

import math
from dataclasses import dataclass

# p50 = typical request · p90 = what a lognormal workload spec is fitted on (workload/spec/domain/spec.py)
# p99 / p99.9 = the long tail that stalls everyone else's decode (note 04, cause (b))
QUANTILES = (0.5, 0.9, 0.99, 0.999)


@dataclass(frozen=True)
class Reference:
    """A workload we measured with, drawn on the figures for comparison."""

    label: str
    in_tok: int
    out_tok: int


def log_edges(lo: float, hi: float, per_decade: int = 20) -> list[float]:
    """Log-spaced bin edges from lo to hi inclusive.

    Token lengths span 1 … 100k, so a linear axis hides the tail.
    """
    if not 0 < lo < hi:
        raise ValueError("need 0 < lo < hi")
    n = math.ceil(math.log10(hi / lo) * per_decade)
    return [lo * (hi / lo) ** (i / n) for i in range(n + 1)]

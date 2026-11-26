"""SLO tiers, as in the benchmark (configs/slo.yaml)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Tier:
    name: str
    ttft_s: float
    tpot_s: float

    def met_by(self, ttft_s: float | None, tpot_s: float | None) -> bool:
        """TTFT counts the wait in our queue. A one-token answer has no TPOT: judged on TTFT alone."""
        if ttft_s is None or ttft_s > self.ttft_s:
            return False
        return tpot_s is None or tpot_s <= self.tpot_s


TIERS: dict[str, Tier] = {
    "strict": Tier("strict", 0.5, 0.030),
    "standard": Tier("standard", 1.0, 0.050),
    "relaxed": Tier("relaxed", 2.0, 0.100),
}
PASS_RATIO = 0.90  # a tier is kept when this share of requests meets it

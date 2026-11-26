"""Paired A/B design, the pure part (plan gpu-optimization 0.6): ABBA order, same seed per pair, and a
bootstrap interval of the paired difference.

Why: our deltas (0.01-0.03) sit inside seed noise (sd 0.02-0.05), and Modal gives a different L4 per
container. Measuring A and B on the SAME seed (the same request stream) and in the order A B B A inside one
container cancels most of the seed and drift noise; the paired differences then get a bootstrap interval.

Status: the math only. The runner does not alternate two engines yet (VALIDATE_ORDER is not a plan param);
these functions can already pair two existing runs that share seeds (e.g. rep<seed>_U=<n>.json of A and B).
Before pairing, measure.domain.noise.pair_verdict must accept the two runs (same GPU model).
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence


def abba_order(seeds: Sequence[int]) -> list[tuple[str, int]]:
    """Run order for one pair per seed: A B with the 1st seed, B A with the 2nd, A B with the 3rd, …
    (A B B A over two pairs: a linear drift hits A and B equally)."""
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"seeds must be distinct, got {list(seeds)}")
    out: list[tuple[str, int]] = []
    for i, s in enumerate(seeds):
        out += [("A", s), ("B", s)] if i % 2 == 0 else [("B", s), ("A", s)]
    return out


def paired_differences(a: Mapping[int, float], b: Mapping[int, float]) -> list[float]:
    """B - A per seed measured on both sides (sorted by seed); a seed on one side only is left out."""
    return [b[s] - a[s] for s in sorted(set(a) & set(b))]


def bootstrap_interval(
    diffs: Sequence[float], level: float = 0.95, n_boot: int = 10_000, seed: int = 0
) -> dict[str, float | int | None]:
    """{n, mean, lo, hi}: mean paired difference and its percentile bootstrap interval (resampling pairs with
    replacement, seeded: the same input gives the same interval). lo / hi are None with fewer than 2 pairs."""
    n = len(diffs)
    if n == 0:
        return {"n": 0, "mean": None, "lo": None, "hi": None}
    mean = sum(diffs) / n
    if n < 2:
        return {"n": n, "mean": round(mean, 6), "lo": None, "hi": None}
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(n_boot))
    tail = (1 - level) / 2
    lo, hi = means[int(tail * (n_boot - 1))], means[int(round((1 - tail) * (n_boot - 1)))]
    return {"n": n, "mean": round(mean, 6), "lo": round(lo, 6), "hi": round(hi, 6)}


def paired_verdict(a: Mapping[int, float], b: Mapping[int, float], level: float = 0.95) -> dict:
    """bootstrap_interval of B - A plus a reading: `B better` / `B worse` when the interval excludes 0,
    `inside noise` when it holds 0, `too few pairs` below 2 pairs."""
    out = bootstrap_interval(paired_differences(a, b), level)
    if out["lo"] is None:
        reading = "too few pairs"
    elif out["lo"] > 0:
        reading = "B better"
    elif out["hi"] < 0:
        reading = "B worse"
    else:
        reading = "inside noise"
    return out | {"level": level, "reading": reading}

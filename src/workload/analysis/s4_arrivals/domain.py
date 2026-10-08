"""F3 step 4 — arrival-pattern formulas (pure numpy, no data access)."""

from __future__ import annotations

import numpy as np

MINUTE = 60.0
HOUR = 3600.0


def bucket_counts(ts: np.ndarray, width: float) -> np.ndarray:
    """Requests per `width`-second bucket, first to last bucket (empty buckets count 0)."""
    idx = np.floor(ts / width).astype(np.int64)
    return np.bincount(idx - idx.min())


def peak_factor(counts: np.ndarray) -> float:
    """Busiest bucket ÷ mean bucket: how much capacity beyond the average a provider must hold."""
    m = counts.mean()
    return float(counts.max() / m) if m > 0 else float("nan")


def interarrival_cv(ts: np.ndarray) -> float:
    """Coefficient of variation of gaps between consecutive requests. Poisson = 1; > 1 = bursty."""
    gaps = np.diff(np.sort(ts))
    m = gaps.mean()
    return float(gaps.std() / m) if m > 0 else float("nan")


def hour_of_day_profile(hourly: np.ndarray, first_hour: int = 0) -> np.ndarray:
    """Mean requests per hour for each hour of the day (24 values); `first_hour` = hour index of hourly[0]."""
    hod = (np.arange(len(hourly)) + first_hour) % 24
    sums = np.bincount(hod, weights=hourly, minlength=24)
    n = np.bincount(hod, minlength=24)
    return sums / np.maximum(n, 1)

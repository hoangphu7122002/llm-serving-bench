"""F3 step 7 — trace statistics → workload spec, and the spec-vs-trace comparison (pure numpy)."""

from __future__ import annotations

import math
import random

import numpy as np

from workload.spec.domain.spec import Length

PLACEHOLDER_FOLLOWUP = {
    "chat": {"median": 60, "p90": 250},
    "rag": {"median": 40, "p90": 150},
    "code": {"median": 80, "p90": 400},
}  # the traces carry no per-turn new tokens (BurstGPT in_tok is the whole history) → kept from the draft


def turn_stats(turns: np.ndarray, sessions: np.ndarray) -> dict:
    """Median / p90 / max / mean of turns per session from the histogram (last bucket = "max or more")."""
    cum = np.cumsum(sessions) / sessions.sum()
    q = lambda p: int(turns[np.searchsorted(cum, p)])  # noqa: E731
    return {
        "median": q(0.5),
        "p90": q(0.9),
        "max": int(turns.max()),
        "mean": float((turns * sessions).sum() / sessions.sum()),
    }


def request_mix(code_share: float, chat_rag: dict[str, float]) -> dict[str, float]:
    """Request mix with code fixed by assumption; chat : rag keeps the trace ratio."""
    rest = 1 - code_share
    return {
        "chat": rest * chat_rag["chat"] / (chat_rag["chat"] + chat_rag["rag"]),
        "rag": rest * chat_rag["rag"] / (chat_rag["chat"] + chat_rag["rag"]),
        "code": code_share,
    }


SINGLE_TURN = ("rag", "code")  # their trace rows are independent requests, not conversations


def spec_mean_turns(turns: dict, n: int = 200_000, seed: int = 0) -> float:
    """Mean turns the spec will actually generate from {median, p90, max} (lognormal, rounded, clipped)."""
    p90 = max(turns["p90"], turns["median"] + 1)
    length, rng = Length.lognormal(turns["median"], p90, max=turns["max"]), random.Random(seed)
    return sum(max(1, length.sample(rng)) for _ in range(n)) / n


def session_shares(request_share: dict[str, float], mean_turns: dict[str, float]) -> dict[str, float]:
    """Share of requests → share of sessions: a class with longer sessions makes more requests per session.

    share_session ∝ share_request ÷ mean turns, normalised to 1.
    """
    w = {c: s / mean_turns[c] for c, s in request_share.items()}
    total = sum(w.values())
    return {c: v / total for c, v in w.items()}


def ks_statistic(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sample Kolmogorov–Smirnov: largest gap between the two empirical CDFs (0 = same, 1 = disjoint)."""
    a, b = np.sort(a), np.sort(b)
    grid = np.concatenate([a, b])
    return float(
        np.abs(
            np.searchsorted(a, grid, side="right") / len(a) - np.searchsorted(b, grid, side="right") / len(b)
        ).max()
    )


def _len(median: float, p90: float, cap: float) -> str:
    median = max(1, round(median))
    p90 = max(median + 1, round(p90))  # lognormal needs p90 > median
    return f"{{median: {median}, p90: {p90}, max: {max(p90, round(cap))}}}"


def fit_truncated_lognormal(median: float, p90: float, max_s: float, iters: int = 60) -> tuple[float, float]:
    """(median, p90) of the UNtruncated lognormal whose truncation at max_s has the given median and p90.

    Truncated CDF = Φ((ln x − μ)/σ) / Φ((ln max − μ)/σ); fixed-point iteration on μ, σ (converges in a few
    dozen steps for p90 < max_s). s6: 103 / 1032 / 3600 → ≈ 116 / 1567 (truncated mean ≈ 352 s,
    trace 351.5)."""
    from statistics import NormalDist

    nd, z90 = NormalDist(), NormalDist().inv_cdf(0.9)
    mu, sigma = math.log(median), math.log(p90 / median) / z90
    for _ in range(iters):
        top = nd.cdf((math.log(max_s) - mu) / sigma)
        q50, q90 = nd.inv_cdf(0.5 * top), nd.inv_cdf(0.9 * top)  # truncated quantiles in z units
        sigma = (math.log(p90) - math.log(median)) / (q90 - q50)
        mu = math.log(median) - q50 * sigma
    return math.exp(mu), math.exp(mu + z90 * sigma)


def render_yaml(
    shares: dict[str, float],
    lengths: dict[str, dict[str, float]],
    turns: dict,
    think: tuple[float, float, float],
    source_note: str,
) -> str:
    """The spec file. `lengths[class]` has in_p50 in_p90 in_cap out_p50 out_p90 out_cap."""
    turns_p90 = max(turns["p90"], turns["median"] + 1)
    rows = []
    for c, share in shares.items():
        L, f = lengths[c], PLACEHOLDER_FOLLOWUP[c]
        single = ", turns: 1" if c in SINGLE_TURN else ""
        rows.append(
            f"  {c}: {{share: {share:.4f}, first_tok: {_len(L['in_p50'], L['in_p90'], L['in_cap'])}, "
            f"followup_tok: {{median: {f['median']}, p90: {f['p90']}}}, "
            f"out_tok: {_len(L['out_p50'], L['out_p90'], L['out_cap'])}{single}}}"
        )
    return (
        '# "Internal assistant" mix, fitted on the real traces: make analysis STEP=export_spec (F3 s7).\n'
        f"{source_note}\n"
        "# Lengths: {median, p90, max} = lognormal clipped to max.\n"
        "name: assistant-mix\nclasses:\n" + "\n".join(rows) + "\n"
        f"turns: {{median: {turns['median']}, p90: {turns_p90}, max: {turns['max']}}}\n"
        f"think: {{median_s: {think[0]:.0f}, p90_s: {think[1]:.0f}, max_s: {think[2]:.0f}}}\n"
    )

"""Repeats of fixed load levels (plan param VALIDATE_REPEATS): every U measured once per seed.

One seed = another request stream of the SAME load (other prompts, think times, arrival order), so the spread
of attainment over the seeds is the measurement noise of the level: the error bar of a capacity number.
Files: levels/rep<seed>_U=<n>.{parquet,json,…}; the base levels (levels/U=<n>.*) and the search's
levels/confirm_U=<n>.* are other things and never mix with them.
"""

from __future__ import annotations

import re

_STEM = re.compile(r"rep(?P<seed>\d+)_U=(?P<users>\d+)")


def rep_stem(seed: int, users: int) -> str:
    return f"rep{seed}_U={users}"


def parse_rep_stem(stem: str) -> tuple[int, int] | None:
    """`rep2_U=260` -> (seed 2, users 260); any other level name (U=260, confirm_U=260) -> None."""
    m = _STEM.fullmatch(stem)
    return (int(m["seed"]), int(m["users"])) if m else None


def repeat_jobs(levels: list[int], seeds: list[int]) -> list[tuple[int, int]]:
    """(users, seed) in the order they run: levels ascending, the seeds of a level one after the other.
    A deadline cut then drops the repeats of the highest level first."""
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError(f"repeat seeds must be a non-empty list of distinct integers, got {seeds}")
    return [(u, s) for u in sorted(set(levels)) for s in seeds]


def repeat_users(
    rep_atts: dict[int, list[dict[str, float]]], tiers: list[str], pass_ratio: float
) -> dict[str, int]:
    """Users per tier of a repeats run: the highest U whose MEAN attainment over its finished repeats passes.
    A U with no finished repeat (deadline stop at its first seed: empty list) is skipped, not divided by 0."""
    return {
        t: max(
            (u for u, a in rep_atts.items() if a and sum(x[t] for x in a) / len(a) >= pass_ratio),
            default=0,
        )
        for t in tiers
    }


def summary_rows(levels: list[dict], tiers: list[str]) -> list[dict]:
    """summary.parquet rows of a repeats run: one per U, the mean over its repeats (`repeats` = how many).
    levels = levels/rep*_U=*.json contents."""
    by_u: dict[int, list[dict]] = {}
    for lv in levels:
        by_u.setdefault(int(lv["users"]), []).append(lv)
    mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
    return [
        {
            "users": u,
            "repeats": len(group),
            "n": round(mean([g["n"] for g in group])),
            "n_failed": round(mean([g["n_failed"] for g in group])),
            "total_tps": mean([g["total_tps"] for g in group]),
            **{f"attainment_{t}": mean([g["attainment"][t] for g in group]) for t in tiers},
            # admission control (note 16 §9.2): always next to attainment when the levels have it
            **(
                {"reject_rate": mean([g.get("reject_rate", 0.0) for g in group])}
                if any("reject_rate" in g for g in levels)
                else {}
            ),
        }
        for u, group in sorted(by_u.items())
    ]

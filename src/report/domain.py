"""Session report: the tables and verdicts, as pure functions (no file access)."""

from __future__ import annotations

PASS_RATIO = 0.90  # config/slo.yaml pass_ratio


def md_table(headers: list[str], rows: list[list]) -> str:
    """A Markdown table; None shows as an en dash."""
    cell = lambda v: "–" if v is None else str(v)  # noqa: E731
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(cell(v) for v in r) + " |" for r in rows]
    return "\n".join(lines)


def capacity_rows(capacity: dict[str, dict]) -> list[dict]:
    """One row per config × SLO tier of each capacity.json; users rounded (Little's law, mean think time)."""
    rows = []
    for config, cap in capacity.items():
        for t in cap["tiers"]:
            rows.append(
                {
                    "config": config,
                    "tier": t["tier"],
                    "c_max": t["c_max"],
                    "r_mean_s": round(t["r_mean_s"], 2) if t["r_mean_s"] is not None else None,
                    "users": round(t["users_mean_z"]),
                    "users_median_z": round(t["users_median_z"]),
                }
            )
    return rows


def validation_verdict(attainment: dict[str, float], tier: str = "standard") -> str:
    """Does the Little's-law user count hold its SLO in the closed-loop run with real think time?"""
    if tier not in attainment:
        return "not measured"
    a = attainment[tier]
    if a >= PASS_RATIO:
        return f"holds: {a:.1%} of requests met the {tier} tier (≥ {PASS_RATIO:.0%})"
    return f"does not hold: {a:.1%} met the {tier} tier (< {PASS_RATIO:.0%})"

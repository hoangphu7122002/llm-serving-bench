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


def _pct(values: list[float], q: float) -> float | None:
    """Linear-interpolated percentile (numpy's default), None for no values."""
    if not values:
        return None
    v = sorted(values)
    pos = q * (len(v) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (pos - lo) * (v[hi] - v[lo])


def cache_rows(runs: dict[str, dict]) -> list[dict]:
    """One row per cache run (radix on / off / HiCache) at its fixed U.

    runs[name] = {"level": levels/U=<u>.json, "ttft_s": [...], "ttft_followup_s": [...] (turns ≥ 2)}."""
    rows = []
    for name, r in runs.items():
        lv, ttft, follow = r["level"], r.get("ttft_s", []), r.get("ttft_followup_s", [])
        ms = lambda x: None if x is None else round(1e3 * x)  # noqa: E731
        hit = lv.get("prefix_hit")
        rows.append(
            {
                "run": name,
                "users": lv["users"],
                "n": lv["n"],
                "att_standard": round(lv["attainment"].get("standard", float("nan")), 3),
                "ttft_p50_ms": ms(_pct(ttft, 0.5)),
                "ttft_p90_ms": ms(_pct(ttft, 0.9)),
                "followup_ttft_p50_ms": ms(_pct(follow, 0.5)),
                "prefix_hit": None if hit is None else round(hit, 3),
            }
        )
    return rows


def gate_rows(gate: dict[str, dict]) -> list[list]:
    """quality_gate.json → [label, PASS / FAIL, reasons] rows."""
    return [
        [label, "PASS" if g["pass"] else "FAIL", "; ".join(g.get("reasons", [])) or "all thresholds met"]
        for label, g in gate.items()
    ]

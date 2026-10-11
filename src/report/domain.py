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


LAG_WARN_P99_MS = 50.0  # client event-loop lag above this: the load generator itself may be the bottleneck


def level_rows(levels: list[dict], reused: dict[str, dict] | None = None) -> tuple[list[str], list[list]]:
    """(headers, rows) of the measured levels of a validation run + the levels reused from an earlier run,
    sorted by U (numerically). levels = levels/U=<u>.json contents, reused = metadata `reused_levels`."""
    by_u = {int(lv["users"]): {"att": lv["attainment"], "lv": lv, "src": "measured"} for lv in levels}
    for u, att in (reused or {}).items():  # a level both reused and measured now: the new measurement wins
        by_u.setdefault(int(u), {"att": att, "lv": {}, "src": "reused (earlier run)"})
    tiers = sorted(
        {t for e in by_u.values() for t in e["att"]},
        key=lambda t: (
            ("strict", "standard", "relaxed").index(t) if t in ("strict", "standard", "relaxed") else 9
        ),
    )
    headers = ["U", *tiers, "n", "client lag p99 ms", "source"]
    rows = [
        [u, *[e["att"].get(t) for t in tiers], e["lv"].get("n"), e["lv"].get("client_lag_p99_ms"), e["src"]]
        for u, e in sorted(by_u.items())
    ]
    return headers, rows


def lag_warnings(levels: list[dict], limit_ms: float = LAG_WARN_P99_MS) -> list[str]:
    """One line per level whose client event-loop lag p99 is above `limit_ms` (sorted by U)."""
    return [
        f"WARNING: client lag p99 = {lv['client_lag_p99_ms']:.0f} ms "
        f"(max {lv.get('client_lag_max_ms') or 0:.0f} ms) at U = {lv['users']}: "
        "the load generator may be the bottleneck, TTFT / TPOT include client delay"
        for lv in sorted(levels, key=lambda lv: lv["users"])
        if (lv.get("client_lag_p99_ms") or 0) > limit_ms
    ]


def search_rows(meta: dict) -> tuple[list[str], list[list]]:
    """Per searched tier: capacity (largest passing U) and the bracket {pass, fail} the search ended with."""
    users, bracket = meta.get("users") or {}, meta.get("bracket") or {}
    rows = []
    for tier, b in bracket.items():
        done = tier in users
        note = "searched" if done else "NOT finished (stopped)"
        if done and b.get("fail") is None:
            note = "search cap reached: the capacity is at least this"
        rows.append([tier, users.get(tier) if done else None, b.get("pass"), b.get("fail"), note])
    return ["tier", "capacity (max U)", "pass", "fail", "note"], rows


def confirm_rows(confirm: dict[str, dict]) -> tuple[list[str], list[list]]:
    rows = []
    for tier, c in confirm.items():
        if "skipped" in c:
            rows.append([tier, c["U"], None, None, f"skipped: {c['skipped']}"])
        else:
            first = c.get("first")
            rows.append(
                [
                    tier,
                    c["U"],
                    first,
                    c["attainment"],
                    "agrees" if c["agrees"] else "DISAGREES (below the pass ratio)",
                ]
            )
    return ["tier", "U", "first sample", "confirm sample", "verdict"], rows

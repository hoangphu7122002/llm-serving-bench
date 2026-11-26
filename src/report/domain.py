"""Session report: the tables and verdicts, as pure functions (no file access)."""

from __future__ import annotations

from measure.domain.metrics import meets

PASS_RATIO = 0.90  # configs/slo.yaml pass_ratio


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
    rej = has_rejects(levels)
    headers = ["U", *tiers, *(["reject rate"] if rej else []), "n", "client lag p99 ms", "source"]
    rows = [
        [
            u,
            *[e["att"].get(t) for t in tiers],
            *([_rate(e["lv"].get("reject_rate"))] if rej else []),
            e["lv"].get("n"),
            e["lv"].get("client_lag_p99_ms"),
            e["src"],
        ]
        for u, e in sorted(by_u.items())
    ]
    return headers, rows


# ---- admission control (note 16 §9.2): rejected requests (503) are FAILED in attainment ----------------

REJECT_NOTE = (
    "reject rate = share of requests refused with 503 by admission control; they count as FAILED in the "
    "attainment (denominator = every request sent). The attainment of admitted requests alone is never "
    "a verdict."
)


def has_rejects(levels: list[dict]) -> bool:
    """Do these level files carry a reject rate (runs measured since admission control exists)?"""
    return any("reject_rate" in lv for lv in levels)


def _rate(v: float | None) -> str | None:
    return None if v is None else f"{v:.3f}"


def reject_stats(levels: list[dict]) -> dict[int, dict]:
    """U → mean_sd of the reject rate over the repeats of that U ({} when the levels carry none)."""
    by_u: dict[int, list[float]] = {}
    for lv in levels:
        if "reject_rate" in lv:
            by_u.setdefault(int(lv["users"]), []).append(lv["reject_rate"])
    return {u: mean_sd(v) for u, v in sorted(by_u.items())}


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


# ---- repeats (plan final-l4-*): mean ± sd of attainment over the repeats of a level ----------------------

TIER_ORDER = ("strict", "standard", "relaxed")
CLASS_ORDER = ("chat", "rag", "code")


def mean_sd(values: list[float]) -> dict:
    """{n, mean, sd, min, max} of `values`; sd = sample sd (n − 1), None for a single value (no error bar)."""
    n = len(values)
    mean = sum(values) / n
    sd = (sum((v - mean) ** 2 for v in values) / (n - 1)) ** 0.5 if n > 1 else None
    return {"n": n, "mean": mean, "sd": sd, "min": min(values), "max": max(values)}


def repeat_stats(levels: list[dict]) -> dict[int, dict[str, dict]]:
    """U → tier → mean_sd of the attainment over the repeats of that U. levels = levels/rep*_U=*.json."""
    by_u: dict[int, dict[str, list[float]]] = {}
    for lv in levels:
        for tier, att in lv["attainment"].items():
            by_u.setdefault(int(lv["users"]), {}).setdefault(tier, []).append(att)
    return {u: {t: mean_sd(v) for t, v in tiers.items()} for u, tiers in sorted(by_u.items())}


EPS = 1e-9  # float noise: mean − sd exactly at the pass ratio holds


def edge_verdict(stat: dict, pass_ratio: float = PASS_RATIO) -> str:
    """Does the capacity edge hold at this level and tier? RULE: it holds when mean − sd >= pass_ratio (the
    pessimistic end of the error bar still passes); it fails otherwise. One repeat has no sd: judged on the
    mean alone and marked as such."""
    if stat["sd"] is None:
        return ("holds" if stat["mean"] >= pass_ratio else "fails") + " (single run, no sd)"
    return "holds" if stat["mean"] - stat["sd"] >= pass_ratio - EPS else "fails"


def class_attainment(records: list, slo) -> dict[str, float]:
    """Share of each class's requests meeting `slo` (failed ones count as misses): {klass: attainment}.
    records = RequestRecord of one level (the window), slo = shared.types.SLO."""
    seen: dict[str, list[bool]] = {}
    for r in records:
        seen.setdefault(r.klass, []).append(meets(r, slo))
    return {k: sum(v) / len(v) for k, v in seen.items()}


def fmt_pm(stat: dict | None, digits: int = 3) -> str:
    """`0.912 ± 0.011` (sd of one value: `0.912 ± –`); None -> en dash."""
    if stat is None:
        return "–"
    sd = "–" if stat["sd"] is None else f"{stat['sd']:.{digits}f}"
    return f"{stat['mean']:.{digits}f} ± {sd}"


def _tier_key(t: str) -> int:
    return TIER_ORDER.index(t) if t in TIER_ORDER else 9


def repeat_tier_rows(
    stats: dict[int, dict[str, dict]], planned: int | None = None, rejects: dict[int, dict] | None = None
) -> tuple[list[str], list[list]]:
    """Per (U, tier): repeats, mean ± sd, min, max, the capacity-edge verdict and, when the levels carry it
    (`rejects` = reject_stats), the reject rate (mean ± sd) of that U next to the attainment."""
    head = ["U", "tier", "repeats", "mean ± sd", *(["reject rate"] if rejects else []), "min", "max"]
    head.append("capacity edge")
    rows = []
    for u, tiers in stats.items():
        for tier in sorted(tiers, key=_tier_key):
            s = tiers[tier]
            n = f"{s['n']} of {planned}" if planned and s["n"] != planned else s["n"]
            rej = [fmt_pm(rejects.get(u))] if rejects else []
            rows.append([u, tier, n, fmt_pm(s), *rej, f"{s['min']:.3f}", f"{s['max']:.3f}", edge_verdict(s)])
    return head, rows


def repeat_class_rows(
    class_runs: dict[int, dict[str, list[dict[str, float]]]],
) -> tuple[list[str], list[list]]:
    """Per (U, tier): mean ± sd of each class's attainment over the repeats.
    class_runs[U][tier] = one {klass: attainment} per repeat (a repeat without that class is left out)."""
    classes = sorted(
        {k for tiers in class_runs.values() for runs in tiers.values() for run in runs for k in run},
        key=lambda k: CLASS_ORDER.index(k) if k in CLASS_ORDER else 9,
    )
    rows = []
    for u, tiers in sorted(class_runs.items()):
        for tier in sorted(tiers, key=_tier_key):
            cells = []
            for k in classes:
                vals = [run[k] for run in tiers[tier] if k in run]
                cells.append(fmt_pm(mean_sd(vals)) if vals else None)
            rows.append([u, tier, *cells])
    return ["U", "tier", *classes], rows


def edge_rows(stats: dict[int, dict[str, dict]]) -> tuple[list[str], list[list]]:
    """Per tier: the largest measured U whose edge holds (mean − sd >= pass ratio), the next that fails."""
    tiers = sorted({t for s in stats.values() for t in s}, key=_tier_key)
    rows = []
    for tier in tiers:
        holds = [u for u, s in stats.items() if tier in s and edge_verdict(s[tier]).startswith("holds")]
        fails = [u for u, s in stats.items() if tier in s and edge_verdict(s[tier]).startswith("fails")]
        rows.append(
            [
                tier,
                max(holds, default=None),
                min((u for u in fails if u > max(holds, default=0)), default=None),
            ]
        )
    return ["tier", "largest U that holds", "next U (fails)"], rows


def repeat_level_rows(levels: list[dict]) -> tuple[list[str], list[list]]:
    """One row per single repeat: U, seed, attainment per tier, n, client lag p99. levels = rep*_U=*.json.
    A `prefix hit` column (share of prompt tokens served from the cache, 3 decimals) when any level reports
    it (engines run with the cache report on, e.g. plans one-l4-hicache-*)."""
    tiers = sorted({t for lv in levels for t in lv["attainment"]}, key=_tier_key)
    rej = has_rejects(levels)
    hit = any(lv.get("prefix_hit") is not None for lv in levels)
    rows = [
        [
            lv["users"],
            lv.get("seed"),
            *[lv["attainment"].get(t) for t in tiers],
            *([_rate(lv.get("reject_rate"))] if rej else []),
            *([None if lv.get("prefix_hit") is None else f"{lv['prefix_hit']:.3f}"] if hit else []),
            lv.get("n"),
            lv.get("client_lag_p99_ms"),
        ]
        for lv in sorted(levels, key=lambda lv: (lv["users"], lv.get("seed") or 0))
    ]
    head = ["U", "seed", *tiers, *(["reject rate"] if rej else []), *(["prefix hit"] if hit else [])]
    return [*head, "n", "client lag p99 ms"], rows


# ---- sidecar (VALIDATE_SIDECAR, note 26): the embedding load next to the LLM's attainment, per level ----


def sidecar_rows(pairs: list[tuple[str, dict, dict | None]]) -> tuple[list[str], list[list]]:
    """One row per (level, sidecar): pairs = (level stem, <stem>.embed*.json or <stem>.vlm*.json, the level's
    json or None). The LLM's standard attainment next to the sidecar's latency: the owner's criteria side by
    side. With a VLM sidecar (kind "vlm") three columns more (its TTFT / TPOT p95 and SLO attainment); the
    embedding rows leave them empty and the VLM rows leave the embedding latency empty."""

    def ms(d: dict, k: str):
        return None if d.get(k) is None else round(d[k], 1)

    has_vlm = any(s.get("kind") == "vlm" for _, s, _ in pairs)
    rows = []
    for stem, s, lv in pairs:
        vlm = s.get("kind") == "vlm"
        row = [
            stem,
            s.get("model"),
            s.get("rate_per_s"),
            (lv or {}).get("attainment", {}).get("standard"),
            s.get("n"),
            s.get("n_failed"),
            *[None if vlm else ms(s, k) for k in ("p50_ms", "p95_ms", "p99_ms")],
        ]
        if has_vlm:
            att = s.get("attainment") if vlm else None
            row += [ms(s, "ttft_p95_ms") if vlm else None, ms(s, "tpot_p95_ms") if vlm else None]
            row += [None if att is None else round(att, 3)]
        rows.append([*row, s.get("verdict")])
    head = ["level", "sidecar", "calls/s", "LLM standard", "n", "failed", "p50 ms", "p95 ms", "p99 ms"]
    if has_vlm:
        return [*head, "VLM TTFT p95 ms", "VLM TPOT p95 ms", "VLM attainment", "verdict"], rows
    return [*head, "p95 verdict"], rows

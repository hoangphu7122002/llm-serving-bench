"""Winner rule for a probe run: which engine variant serves the most concurrent requests inside the SLO.

A level (variant × C) passes when its p90 TTFT and p90 TPOT are within the "standard" tier limits
(p90 <= limit is the proxy for >= 90 % attainment). A variant's score is the largest C such that this level
AND every smaller measured C pass (0 if none): a lone pass above a failure is noise, not capacity.
Winner = highest score; tie -> higher mean standard-tier attainment over all levels (when recorded; it also
decides when nothing passes), then fewer engine flags (simpler config), then lower p90 TPOT at that level.
Levels with fewer successful requests than the probe's `min_requests` are ignored for both: at C = 1 a probe
window holds only ~25 requests, so one request moves attainment by 4 points (run #3b: eagle3 "won" on 40/44).
"""

from __future__ import annotations

from dataclasses import dataclass

TTFT_P90_LIMIT_MS = 1000.0
TPOT_P90_LIMIT_MS = 50.0
PASS_RATIO = 0.90  # configs/slo.yaml pass_ratio
_IGNORED_FLAGS = {"--port", "--host", "--model-path", "--model"}  # identical in meaning across variants


@dataclass(frozen=True)
class Level:
    variant: str
    concurrency: int
    ttft_p90_ms: float | None
    tpot_p90_ms: float | None
    engine_cmd: str = ""
    att_standard: float | None = (
        None  # share of requests meeting the standard tier (per-class limits), if recorded
    )
    failed: bool = False  # the variant's engine did not start / the level could not be measured
    n: int | None = None  # successful requests at this level, if recorded


def reliable(level: Level, min_requests: int = 0) -> bool:
    """Enough requests to score the level (failed levels always count: they are a real failure)."""
    return level.failed or level.n is None or level.n >= min_requests


@dataclass(frozen=True)
class Ranked:
    variant: str
    score: int  # largest passing C, 0 if none
    tpot_p90_ms: float | None  # at the score level
    engine_flags: list[str]  # ["--chunked-prefill-size 512", ...]
    levels_measured: int
    mean_att: float | None = None  # mean standard-tier attainment over the measured levels (if recorded)


def passes(
    level: Level, ttft_limit_ms: float = TTFT_P90_LIMIT_MS, tpot_limit_ms: float = TPOT_P90_LIMIT_MS
) -> bool:
    """Recorded attainment decides (≥ 0.90, per-class TTFT limits); else the p90 proxy.

    Failed levels and missing metrics (no successful request) never pass."""
    if level.failed:
        return False
    if level.att_standard is not None:
        return level.att_standard >= PASS_RATIO
    if level.ttft_p90_ms is None or level.tpot_p90_ms is None:
        return False
    return level.ttft_p90_ms <= ttft_limit_ms and level.tpot_p90_ms <= tpot_limit_ms


def engine_flags(cmd: str) -> list[str]:
    """`--flag value ...` groups of an engine command line, minus per-run ones (port, model path)."""
    groups: list[list[str]] = []
    for tok in cmd.split():
        if tok.startswith("--"):
            groups.append([tok])
        elif groups:
            groups[-1].append(tok)
    return [" ".join(g) for g in groups if g[0] not in _IGNORED_FLAGS]


def rank(
    levels: list[Level],
    ttft_limit_ms: float = TTFT_P90_LIMIT_MS,
    tpot_limit_ms: float = TPOT_P90_LIMIT_MS,
    min_requests: int = 0,
) -> list[Ranked]:
    """Best first. Empty input -> empty list. Levels with too few requests are left out of score and mean."""
    by_variant: dict[str, list[Level]] = {}
    for lv in levels:
        by_variant.setdefault(lv.variant, []).append(lv)
    out = []
    for variant, lvs in by_variant.items():
        scored = [lv for lv in lvs if reliable(lv, min_requests)]
        ok: list[Level] = []
        for lv in sorted(scored, key=lambda lv: lv.concurrency):  # monotone: stop at the first failing level
            if not passes(lv, ttft_limit_ms, tpot_limit_ms):
                break
            ok.append(lv)
        best = ok[-1] if ok else None
        out.append(
            Ranked(
                variant=variant,
                score=best.concurrency if best else 0,
                tpot_p90_ms=best.tpot_p90_ms if best else None,
                engine_flags=engine_flags(lvs[0].engine_cmd),
                levels_measured=len(lvs),
                mean_att=_mean_att(scored),
            )
        )
    return sorted(
        out,
        key=lambda r: (
            -r.score,
            -(r.mean_att if r.mean_att is not None else -1.0),  # all fail → most requests inside the SLO
            len(r.engine_flags),
            r.tpot_p90_ms if r.tpot_p90_ms is not None else 0.0,
            r.variant,
        ),
    )


def _mean_att(lvs: list[Level]) -> float | None:
    vals = [0.0 if lv.failed else lv.att_standard for lv in lvs if lv.failed or lv.att_standard is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def reason(ranking: list[Ranked]) -> str:
    """One line saying why ranking[0] won."""
    w = ranking[0]
    if w.score == 0:
        if w.mean_att is not None:
            return f"no variant passed the standard SLO at any C; highest mean attainment {w.mean_att:.3f}"
        return "no variant passed the standard SLO at any measured C; first listed by rule only"
    rivals = [r for r in ranking[1:] if r.score == w.score]
    if not rivals:
        runner = f"; next best {ranking[1].variant} at C={ranking[1].score}" if len(ranking) > 1 else ""
        return f"highest score: C={w.score}{runner}"
    r = rivals[0]
    if w.mean_att is not None and r.mean_att is not None and w.mean_att != r.mean_att:
        better = f"{w.mean_att:.3f} > {r.mean_att:.3f}"
        return f"tie at C={w.score} with {r.variant}; higher mean attainment ({better})"
    if len(r.engine_flags) != len(w.engine_flags):
        n, m = len(w.engine_flags), len(r.engine_flags)
        return f"tie at C={w.score} with {r.variant}; fewer engine flags ({n} < {m})"
    return f"tie at C={w.score} with {r.variant}; lower tpot_p90_ms ({w.tpot_p90_ms} < {r.tpot_p90_ms})"

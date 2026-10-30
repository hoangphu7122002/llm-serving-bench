"""Noise gate, the pure part: is this run's machine trustworthy, and may two runs be compared?

Why (plan gpu-optimization 0.9): Modal gives a different L4 per container, and our deltas (0.01-0.03) sit
inside seed noise. Before and after each run we record GPU model and UUID, SM clock, throttle reasons, GPU
idle at start and the container (measure/adapters/telemetry.py noise_snapshot → <run>/noise.jsonl).
A run is labelled `noisy` when a check fails, `clean` when all pass, `unchecked` when no GPU could be read
(laptop, CI).

Checks:
  busy at start      before the engine starts, any GPU above IDLE_UTIL_MAX_PCT during the idle window (5 s)
  throttled          any snapshot with a hardware / thermal / power-brake reason (BAD_THROTTLE), or a software
                     power cap while idle; the power cap UNDER LOAD is a finding, not noise (telemetry)
  machine changed    GPU models or UUIDs differ between snapshots (a resume onto another container)
A/B pair: pair_verdict rejects two runs on different GPU models. Parity probe (a variant must match the base
at light load before high load runs): parity_verdict is the HOOK; the runner does not call it yet (it needs
both engines in one container, the ABBA design of plan item 0.6).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from measure.domain.telemetry import IDLE_BIT, throttle_names

IDLE_UTIL_MAX_PCT = 5.0
IDLE_S = 5.0
BAD_THROTTLE = 0x8 | 0x20 | 0x40 | 0x80  # hw_slowdown, sw_thermal, hw_thermal, hw_power_brake
SW_POWER_CAP = 0x4
CLEAN, NOISY, UNCHECKED = "clean", "noisy", "unchecked"


def summarize_reads(reads: Sequence[Sequence[dict]]) -> list[dict]:
    """Several nvidia-smi reads (parse_smi rows) of one idle window → one entry per GPU: identity, last SM
    clock, max SM clock, OR of every throttle mask, highest util seen."""
    by_gpu: dict = {}
    for rows in reads:
        for r in rows:
            g = by_gpu.setdefault(
                r["gpu_id"],
                {
                    "gpu_id": r["gpu_id"],
                    "uuid": r["uuid"],
                    "name": r["name"],
                    "throttle": 0,
                    "util_max": None,
                },
            )
            g["sm_clock_mhz"] = r.get("sm_clock_mhz")
            g["sm_clock_max_mhz"] = r.get("sm_clock_max_mhz")
            g["throttle"] |= r.get("throttle") or 0
            if r.get("util_gpu") is not None:
                g["util_max"] = max(g["util_max"] or 0.0, r["util_gpu"])
    out = []
    for g in sorted(by_gpu.values(), key=lambda g: (g["gpu_id"] is None, g["gpu_id"])):
        out.append(g | {"throttle": hex(g["throttle"]), "throttle_names": throttle_names(g["throttle"])})
    return out


def snapshot_failures(snap: Mapping, idle_util_max_pct: float = IDLE_UTIL_MAX_PCT) -> list[str]:
    """Failed checks of one snapshot ({phase, gpus, …}); [] when clean or unreadable."""
    out = []
    for g in snap.get("gpus") or []:
        mask = int(g.get("throttle") or "0x0", 16)
        if mask & BAD_THROTTLE:
            names = throttle_names(mask & BAD_THROTTLE)
            out.append(f"{snap.get('phase')}: GPU {g['gpu_id']} throttled ({', '.join(names)})")
        elif mask & SW_POWER_CAP and mask & IDLE_BIT:
            out.append(f"{snap.get('phase')}: GPU {g['gpu_id']} power-capped while idle")
        if snap.get("phase") == "before" and (g.get("util_max") or 0) > idle_util_max_pct:
            out.append(
                f"before: GPU {g['gpu_id']} busy at start (util max {g['util_max']:.0f} % > "
                f"{idle_util_max_pct:.0f} % over {snap.get('idle_s', IDLE_S):.0f} s)"
            )
    return out


def gpu_models(snaps: Sequence[Mapping]) -> list[str]:
    return sorted({g["name"] for s in snaps for g in s.get("gpus") or [] if g.get("name")})


def noise_verdict(snaps: Sequence[Mapping], idle_util_max_pct: float = IDLE_UTIL_MAX_PCT) -> dict:
    """{label, reasons, gpu_models, gpu_uuids, snapshots} over every snapshot of a run (each start's
    `before`, each end's `after`; a resumed run has several). `unchecked` when no snapshot read a GPU."""
    read = [s for s in snaps if s.get("gpus")]
    out = {
        "gpu_models": gpu_models(read),
        "gpu_uuids": sorted({g["uuid"] for s in read for g in s["gpus"] if g.get("uuid")}),
        "snapshots": len(snaps),
    }
    if not read:
        why = sorted({s.get("unavailable") or "no GPU read" for s in snaps}) or ["no snapshot"]
        return {"label": UNCHECKED, "reasons": why} | out
    reasons = [r for s in read for r in snapshot_failures(s, idle_util_max_pct)]
    if len(out["gpu_models"]) > 1:
        reasons.append(f"GPU model changed between snapshots: {', '.join(out['gpu_models'])}")
    uuid_sets = {tuple(sorted(g.get("uuid") or "" for g in s["gpus"])) for s in read}
    if len(uuid_sets) > 1:
        reasons.append("GPU UUIDs changed between snapshots (another machine, e.g. a resume)")
    return {"label": NOISY if reasons else CLEAN, "reasons": reasons} | out


def pair_verdict(a: Mapping, b: Mapping) -> tuple[bool, str]:
    """May runs A and B (their metadata["noise"]) be compared as an A/B pair? Rejected when both have known
    GPU models and they differ; accepted with a note when either side is unchecked."""
    ma, mb = a.get("gpu_models") or [], b.get("gpu_models") or []
    if not ma or not mb:
        return True, "unchecked: GPU model unknown on one side"
    if ma != mb:
        return False, f"different GPU models: {', '.join(ma)} vs {', '.join(mb)}"
    noisy = [n for n, m in (("A", a), ("B", b)) if m.get("label") == NOISY]
    return True, (f"same GPU model; noisy: {', '.join(noisy)}" if noisy else "same GPU model")


def parity_verdict(
    base: Mapping[str, float], variant: Mapping[str, float], tol: float = 0.02
) -> tuple[bool, list[str]]:
    """HOOK (not called by the runner yet): at light load a variant must match its base. `base` / `variant`
    = attainment per tier of the same light level; a tier where the variant is more than `tol` below fails."""
    worse = [t for t in base if t in variant and variant[t] < base[t] - tol]
    return not worse, [f"{t}: {variant[t]:.3f} < base {base[t]:.3f} - {tol}" for t in worse]

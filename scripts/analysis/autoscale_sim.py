"""Offline autoscaling simulation: cost and SLO-violation minutes of a 1 / 2 / 4 replica endpoint vs a static 4 x L4 (note 25).

    python scripts/analysis/autoscale_sim.py [--out docs/reports/autoscale-sim.md]

CPU only, stdlib. One step = 1 minute. State n in {1, 2, 4} replicas (1 GPU each); capacity = the measured standard edge of that layout
(EDGE); a replica that is starting costs money but serves nothing for START_MIN minutes. Users U(t) come from synthetic profiles.
Policy (note 25): target = smallest state with U <= UP_FRAC * edge (jump straight to it, several replicas at once); scale up as soon as the
target is above the active state; scale down one state when U <= DOWN_USERS[n] for DOWN_MIN minutes; never below 1.
A minute violates when U > edge of the replicas that are READY (no queue model: that is the "standard holds / fails" line of the study).
Pure helpers (no I/O): profile_*, simulate, summarize; tests: tests/unit/scripts/test_autoscale_sim.py. The edges are measured on SGLang
without LoRA (1 x L4: 225, held in 1 seed, 260 fails; 2 x L4: 640; 4 x L4: 1200); not measured on a VLM or with LoRA.
"""

# ruff: noqa: E501  (docstring and report lines are wide)
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EDGE = {1: 225, 2: 640, 4: 1200}  # standard edge, users
STATES = (1, 2, 4)
PRICE_GPU_H = 1.1  # USD per L4-hour, estimate (Modal L4:4 ~ $4.4/h)
START_MIN = 4  # minutes to bring a replica up (measured 220-270 s on SGLang, note 32)
UP_FRAC = 0.70
DOWN_USERS = {2: 100, 4: 300}  # absolute thresholds of note 25 (2 -> 1 below 100, 4 -> 2 below 300)
DOWN_MIN = 10


def profile_weekday() -> list[float]:
    """Night 50 users, ramp 8-10 h, 1200 from 10 to 12, lunch dip 600, 1200 from 13 to 16, ramp down 16-18 h."""
    pts = [
        (0, 50),
        (8, 50),
        (10, 1200),
        (12, 1200),
        (12.5, 600),
        (13, 600),
        (13.5, 1200),
        (16, 1200),
        (18, 50),
        (24, 50),
    ]
    return _interp(pts)


def profile_weekend() -> list[float]:
    return [50.0] * 1440


def profile_spike() -> list[float]:
    """100 users, then 100 -> 1200 in 5 min at 10:00, hold 30 min, back to 100 in 5 min."""
    u = [100.0] * 1440
    t0 = 600
    for i in range(1440):
        if t0 <= i < t0 + 5:
            u[i] = 100 + (1200 - 100) * (i - t0 + 1) / 5
        elif t0 + 5 <= i < t0 + 35:
            u[i] = 1200.0
        elif t0 + 35 <= i < t0 + 40:
            u[i] = 1200 - (1200 - 100) * (i - (t0 + 35) + 1) / 5
    return u


def _interp(points: list[tuple[float, float]]) -> list[float]:
    out = []
    for m in range(1440):
        h = m / 60
        for (h0, u0), (h1, u1) in zip(points, points[1:], strict=False):
            if h0 <= h <= h1:
                out.append(u0 + (u1 - u0) * (h - h0) / (h1 - h0) if h1 > h0 else u1)
                break
    return out


def target_state(u: float) -> int:
    for n in STATES:
        if u <= UP_FRAC * EDGE[n]:
            return n
    return STATES[-1]


@dataclass
class Result:
    cost: float  # USD per day
    violating_min: int
    worst_over: float  # max U / edge of the ready state (> 1 = over the line)
    max_replicas: int


def simulate(users: list[float], start_min: int = START_MIN, start_state: int = 1) -> Result:
    ready, starting, low = start_state, [], 0  # starting = list of (ready_at_minute, extra_replicas)
    gpu_min = viol = 0
    worst, maxr = 0.0, start_state
    for t, u in enumerate(users):
        starting_done = [s for s in starting if s[0] <= t]
        starting = [s for s in starting if s[0] > t]
        for _, extra in starting_done:
            ready += extra
        pending = sum(e for _, e in starting)
        have = ready + pending
        want = target_state(u)
        if want > have:
            starting.append((t + start_min, want - have))
            pending += want - have
        elif ready in DOWN_USERS and not pending and u <= DOWN_USERS[ready]:
            low += 1
            if low >= DOWN_MIN:
                ready = STATES[STATES.index(ready) - 1]
                low = 0
        else:
            low = 0
        gpu_min += ready + pending
        maxr = max(maxr, ready + pending)
        edge = EDGE[ready] if ready in EDGE else EDGE[max(k for k in EDGE if k <= ready)]
        worst = max(worst, u / edge)
        viol += u > edge
    return Result(gpu_min / 60 * PRICE_GPU_H, viol, worst, maxr)


def static_cost(n: int) -> float:
    return n * 24 * PRICE_GPU_H


def summarize() -> str:
    rows = []
    for name, prof in (
        ("weekday", profile_weekday()),
        ("weekend", profile_weekend()),
        ("spike", profile_spike()),
    ):
        r = simulate(prof)
        s4 = sum(u > EDGE[4] for u in prof)
        rows.append(
            f"| {name} | autoscale 1/2/4 | ${r.cost:.0f} | {r.violating_min} | {r.worst_over:.2f} | {r.max_replicas} |\n"
            f"| {name} | static 4 x L4 | ${static_cost(4):.0f} | {s4} | {max(prof) / EDGE[4]:.2f} | 4 |\n"
            f"| {name} | static 1 x L4 (24/7) | ${static_cost(1):.0f} | {sum(u > EDGE[1] for u in prof)} | {max(prof) / EDGE[1]:.2f} | 1 |"
        )
    head = "| profile | policy | cost / day | minutes over the edge | worst U / edge | max replicas |\n|---|---|---|---|---|---|\n"
    return head + "\n".join(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "docs/reports/autoscale-sim.md"))
    a = ap.parse_args()
    text = (
        "# Autoscaling simulation (note 25)\n\n"
        f"Edges (standard): {EDGE}; start {START_MIN} min; price ${PRICE_GPU_H}/GPU-h (estimate); scale up at U > {UP_FRAC:.0%} of the edge, "
        f"down after {DOWN_MIN} min below {DOWN_USERS}; 1 step = 1 min. Not measured on a VLM or with LoRA.\n\n"
        + summarize()
        + "\n"
    )
    Path(a.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()

"""Shared-box guard, the pure part: is the box idle before a run, and did anyone else use it during the run?

Why: the 2× L40S lab box is shared with other projects that log in as the same Unix user, so "ours" is the
process tree of our launcher, not a user name (docs/research/l40s-box/research_report.md, rules 1-3).
A sample = one read of the whole box:
    {"t": s, "gpus": parse_gpus rows, "apps": parse_apps rows, "ours": [pids of our tree],
     "load1": float, "cores": int}
(measure/box_guard_io.py takes them). Throttling is not judged here: measure/noise.py does that for
every vendor.

    idle gate     every GPU util <= util_max_pct, memory <= mem_max_mib, no compute app, no hidden memory
                  (used - listed apps > hidden_mib), host load1 < load_idle_frac * cores; for idle_s seconds
    interference  a compute app not in our tree, on ANY GPU (a neighbour on the other card still shares PCIe
                  and host); the other GPU (not ours) above sibling_util_pct for persist_s; host load1 >=
                  load_busy_frac * cores for persist_s
    verdict       clean (no event) · interference (any event) · unchecked (no sample)
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, fields, replace

CLEAN, INTERFERENCE, UNCHECKED = "clean", "interference", "unchecked"
# `nvidia-smi --query-gpu=<GPU_QUERY> --format=csv,noheader,nounits` and `--query-compute-apps=<APP_QUERY>`
GPU_QUERY = ("index", "uuid", "utilization.gpu", "memory.used")
APP_QUERY = ("gpu_uuid", "pid", "used_memory")


@dataclass(frozen=True)
class GuardRule:
    idle_s: float = 30.0
    util_max_pct: float = 5.0
    mem_max_mib: float = 1024.0
    hidden_mib: float = 512.0
    load_idle_frac: float = 0.5
    load_busy_frac: float = 0.8
    sibling_util_pct: float = 50.0
    persist_s: float = 10.0

    @classmethod
    def from_mapping(cls, m: Mapping, strict: bool = True) -> GuardRule:
        """Defaults with the given keys replaced; an unknown key raises KeyError (strict) or is dropped."""
        names = {f.name for f in fields(cls)}
        unknown = set(m) - names
        if unknown and strict:
            raise KeyError(f"unknown guard keys: {sorted(unknown)} (known: {sorted(names)})")
        return replace(cls(), **{k: float(v) for k, v in m.items() if k in names})


def _num(s: str) -> float | None:
    try:
        return float(s)
    except ValueError:
        return None  # [N/A], [Not Supported], …


def _rows(text: str, n: int) -> list[list[str]]:
    out = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == n:
            out.append(parts)
    return out


def parse_gpus(text: str) -> list[dict]:
    return [
        {"gpu_id": int(i), "uuid": u, "util_gpu": _num(util), "mem_used_mib": _num(mem)}
        for i, u, util, mem in _rows(text, len(GPU_QUERY))
    ]


def parse_apps(text: str) -> list[dict]:
    out = []
    for uuid, pid, mem in _rows(text, len(APP_QUERY)):
        if pid.isdigit():
            out.append({"uuid": uuid, "pid": int(pid), "mem_mib": _num(mem)})
    return out


def idle_failures(sample: Mapping, rule: GuardRule, gpus: Collection[int] | None = None) -> list[str]:
    """Why one sample is not idle; [] when it is. `gpus`: only these GPUs (the run's); None = every GPU."""
    out = []
    apps_by_gpu: dict[str, list[dict]] = {}
    for a in sample.get("apps", []):
        apps_by_gpu.setdefault(a["uuid"], []).append(a)
    for g in sample.get("gpus", []):
        i, util, mem = g["gpu_id"], g["util_gpu"], g["mem_used_mib"]
        if gpus is not None and i not in gpus:
            continue
        if util is None or mem is None:
            out.append(f"gpu {i} unreadable")
            continue
        if util > rule.util_max_pct:
            out.append(f"gpu {i} util {util:g} % > {rule.util_max_pct:g}")
        if mem > rule.mem_max_mib:
            out.append(f"gpu {i} memory {mem:g} MiB > {rule.mem_max_mib:g}")
        apps = apps_by_gpu.get(g["uuid"], [])
        for a in apps:
            out.append(f"gpu {i} compute app pid {a['pid']}")
        listed = sum(a["mem_mib"] or 0.0 for a in apps)
        if apps and mem - listed > rule.hidden_mib:
            out.append(f"gpu {i} hidden memory {mem - listed:g} MiB not explained by listed apps")
    load, cores = sample.get("load1"), sample.get("cores")
    if load is not None and cores and load >= rule.load_idle_frac * cores:
        out.append(f"host load {load:.1f} >= {rule.load_idle_frac:g} x {cores} cores")
    if not sample.get("gpus"):
        out.append("no gpu read")
    return out


def idle_window(
    samples: Sequence[Mapping], rule: GuardRule, gpus: Collection[int] | None = None
) -> tuple[bool, list[str]]:
    """Idle when the time since the last busy sample (or since the first sample) reaches idle_s."""
    if not samples:
        return False, ["no samples"]
    since, last_busy = samples[0]["t"], []
    for s in samples:
        why = idle_failures(s, rule, gpus)
        if why:
            since, last_busy = s["t"], why
    clean_s = samples[-1]["t"] - since
    if clean_s >= rule.idle_s:
        return True, []
    return False, [f"clean for {clean_s:g} s of {rule.idle_s:g} s", *last_busy]


def _spans(flags: Iterable[tuple[float, bool]]) -> list[tuple[float, float]]:
    """Consecutive runs of True as (t_first, t_last)."""
    out, start, last = [], None, None
    for t, on in flags:
        if on and start is None:
            start = t
        if not on and start is not None:
            out.append((start, last))
            start = None
        last = t
    if start is not None:
        out.append((start, last))
    return out


def interference_events(samples: Sequence[Mapping], our_gpus: set[int], rule: GuardRule) -> list[dict]:
    """foreign_pid: a process outside our tree on one of OUR GPUs. sibling_busy: another GPU above
    sibling_util_pct for persist_s (a light neighbour there, e.g. an idle embedding server, is allowed).
    host_busy: host load above load_busy_frac for persist_s."""
    events: dict[tuple, dict] = {}
    for s in samples:
        ours = set(s.get("ours", []))
        our_uuids = {g["uuid"] for g in s.get("gpus", []) if g["gpu_id"] in our_gpus}
        for a in s.get("apps", []):
            if a["pid"] in ours or a["uuid"] not in our_uuids:
                continue
            ev = events.setdefault(
                ("foreign_pid", a["pid"], a["uuid"]),
                {"kind": "foreign_pid", "pid": a["pid"], "gpu": a["uuid"], "t_start": s["t"]},
            )
            ev["t_end"] = s["t"]
            ev["mem_mib"] = a["mem_mib"]
    out = sorted(events.values(), key=lambda e: e["t_start"])
    ids = sorted({g["gpu_id"] for s in samples for g in s.get("gpus", [])} - set(our_gpus))
    for i in ids:
        flags = [
            (s["t"], any(g["gpu_id"] == i and (g["util_gpu"] or 0) > rule.sibling_util_pct
                         for g in s["gpus"]))
            for s in samples
        ]
        for a, b in _spans(flags):
            if b - a >= rule.persist_s:
                out.append({"kind": "sibling_busy", "gpu_id": i, "t_start": a, "t_end": b})
    host = [
        (s["t"], s.get("load1") is not None and bool(s.get("cores"))
         and s["load1"] >= rule.load_busy_frac * s["cores"])
        for s in samples
    ]
    for a, b in _spans(host):
        if b - a >= rule.persist_s:
            out.append({"kind": "host_busy", "t_start": a, "t_end": b})
    return out


def verdict(events: Sequence[Mapping], samples: int) -> dict:
    if samples == 0:
        label = UNCHECKED
    else:
        label = INTERFERENCE if events else CLEAN
    return {"verdict": label, "samples": samples, "events": list(events)}

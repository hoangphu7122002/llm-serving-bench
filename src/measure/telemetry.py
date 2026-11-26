"""Per-second run telemetry, the pure part: parse `nvidia-smi` and /proc text, CPU %, level summaries.

Why (plan gpu-optimization 0.5 / 0.10): the NVML sampler (measure/adapters/gpu.py) shows util % and power,
which never looked saturated on the L4; nobody logged SM clocks, throttle reasons, the engine's CPU or the
client's own CPU. These answer "power-capped? CPU-bound? is the load generator the limit?" in every later
run. The I/O side (running nvidia-smi, reading /proc) is measure/adapters/telemetry.py; no file access here.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

# `nvidia-smi --query-gpu=<these> --format=csv,noheader,nounits`, in this order (KEYS = our names)
SMI_FIELDS = (
    "index",
    "uuid",
    "name",
    "utilization.gpu",
    "utilization.memory",
    "clocks.sm",
    "clocks.mem",
    "clocks.max.sm",
    "power.draw",
    "clocks_throttle_reasons.active",
)
# newer drivers name the last field clocks_event_reasons.active (the old name is deprecated): same bits
SMI_EVENT_FIELD = "clocks_event_reasons.active"
KEYS = (
    "gpu_id",
    "uuid",
    "name",
    "util_gpu",
    "util_mem",
    "sm_clock_mhz",
    "mem_clock_mhz",
    "sm_clock_max_mhz",
    "power_w",
    "throttle",
)
# nvmlClocksThrottleReasons bits (NVML docs, nvml.h)
THROTTLE_BITS = {
    0x1: "gpu_idle",
    0x2: "app_clocks",
    0x4: "sw_power_cap",
    0x8: "hw_slowdown",
    0x10: "sync_boost",
    0x20: "sw_thermal",
    0x40: "hw_thermal",
    0x80: "hw_power_brake",
    0x100: "display_clocks",
}
IDLE_BIT = 0x1
LAG_LIMIT_MS = 50.0  # above this the level's TTFT / TPOT include client delay (measure/adapters/lag.py)


def _num(s: str) -> float | None:
    s = s.strip()
    try:
        return float(s)
    except ValueError:  # "[N/A]", "[Not Supported]", "" (gVisor / older drivers)
        return None


def _mask(s: str) -> int | None:
    s = s.strip()
    try:
        return int(s, 16) if s.lower().startswith("0x") else int(s)
    except ValueError:
        return None


def parse_smi(text: str) -> list[dict]:
    """CSV lines of nvidia-smi (SMI_FIELDS order, noheader, nounits) → one dict per GPU (KEYS).
    Unsupported values become None; `throttle` is the reason bit mask as an int. Blank lines are skipped."""
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != len(SMI_FIELDS):
            raise ValueError(f"nvidia-smi line has {len(parts)} fields, expected {len(SMI_FIELDS)}: {line!r}")
        idx = _num(parts[0])
        rows.append(
            {
                "gpu_id": int(idx) if idx is not None else None,
                "uuid": parts[1],
                "name": parts[2],
                "util_gpu": _num(parts[3]),
                "util_mem": _num(parts[4]),
                "sm_clock_mhz": _num(parts[5]),
                "mem_clock_mhz": _num(parts[6]),
                "sm_clock_max_mhz": _num(parts[7]),
                "power_w": _num(parts[8]),
                "throttle": _mask(parts[9]),
            }
        )
    return rows


def throttle_names(mask: int | None) -> list[str]:
    """Reason names of a bit mask (unknown bits as hex); [] for 0 or None."""
    if not mask:
        return []
    names = [n for bit, n in THROTTLE_BITS.items() if mask & bit]
    rest = mask & ~sum(THROTTLE_BITS)
    return names + ([hex(rest)] if rest else [])


# --- processes (/proc/<pid>/stat) ---------------------------------------------------------------------


def parse_stat(text: str) -> dict:
    """/proc/<pid>/stat → {pid, comm, ppid, pgrp, sid, ticks (utime + stime), rss_pages}. comm may hold
    spaces and parentheses, so the fields are read after the LAST ')' (proc(5): field n is rest[n - 3])."""
    head, _, tail = text.rpartition(")")
    pid, _, comm = head.partition("(")
    rest = tail.split()
    return {
        "pid": int(pid),
        "comm": comm,
        "ppid": int(rest[1]),
        "pgrp": int(rest[2]),
        "sid": int(rest[3]),
        "ticks": int(rest[11]) + int(rest[12]),
        "rss_pages": int(rest[21]),
    }


def split_tree(procs: dict[int, dict], root: int) -> tuple[set[int], set[int]]:
    """(client pids, server pids) below `root` (this load generator). Every engine / router / sidecar is
    started in a NEW session and process group (measure/adapters/engine.py start_new_session), so a
    descendant in root's session AND group is the client (the root itself, spawned load workers), any other
    a server. Both ids are compared: one sandbox reporting one of them as 0 still splits the tree."""
    children: dict[int, list[int]] = {}
    for p in procs.values():
        children.setdefault(p["ppid"], []).append(p["pid"])
    if root not in procs:
        return set(), set()
    def ids(p: dict) -> tuple:
        return p["sid"], p.get("pgrp")

    mine = ids(procs[root])
    client, server, todo = {root}, set(), list(children.get(root, []))
    while todo:
        pid = todo.pop()
        (client if ids(procs[pid]) == mine else server).add(pid)
        todo += children.get(pid, [])
    return client, server


def proc_row(
    prev: dict[int, dict],
    cur: dict[int, dict],
    dt_s: float,
    clk_tck: int,
    page_bytes: int,
    root: int,
    skip_comm: Iterable[str] = ("nvidia-smi",),
) -> dict:
    """One per-second row: CPU % (100 = one core) and RSS of the engine side (sum, busiest process) and of the
    client side, from two /proc snapshots `dt_s` apart. A process absent from `prev` (just started) counts
    from the next row on. RSS is a plain sum (shared pages count once per process: an upper bound)."""
    client, server = split_tree(cur, root)
    skip = set(skip_comm)
    row: dict = {}
    for side, pids in (("engine", server), ("client", client)):
        pids = {p for p in pids if cur[p]["comm"] not in skip}
        cpu = {
            p: max(0, cur[p]["ticks"] - prev[p]["ticks"]) / clk_tck / dt_s * 100
            for p in pids
            if p in prev and dt_s > 0
        }
        top = max(cpu, key=cpu.get) if cpu else None
        row |= {
            f"{side}_cpu_pct": round(sum(cpu.values()), 1),
            f"{side}_cpu_max_pct": round(cpu[top], 1) if top is not None else 0.0,
            f"{side}_cpu_max_comm": cur[top]["comm"] if top is not None else "",
            f"{side}_rss_gb": round(sum(cur[p]["rss_pages"] for p in pids) * page_bytes / 1e9, 3),
            f"{side}_procs": len(pids),
        }
    return row


# --- client event-loop lag per second ------------------------------------------------------------------


def lag_per_second(lags: Sequence[float], times: Sequence[float], width_s: float = 1.0) -> dict[int, float]:
    """Worst wake-up delay (ms) in each `width_s` bucket of perf_counter time (bucket = floor(t / width))."""
    out: dict[int, float] = {}
    for lag, t in zip(lags, times, strict=False):
        b = int(t // width_s)
        out[b] = max(out.get(b, 0.0), lag)
    return out


def lag_seconds(lags: Sequence[float], times: Sequence[float], limit_ms: float = LAG_LIMIT_MS) -> dict:
    """{client_lag_s, client_lag_s_over_50ms}: seconds with lag samples, and those whose worst lag > limit."""
    per_s = lag_per_second(lags, times)
    return {
        "client_lag_s": len(per_s),
        "client_lag_s_over_50ms": sum(1 for v in per_s.values() if v > limit_ms),
    }


def lag_edge(levels: Iterable[dict], limit_ms: float = LAG_LIMIT_MS) -> int | None:
    """Smallest U whose client_lag_p99_ms > limit (level jsons): from there the client may cap the edge."""
    over = [lv["users"] for lv in levels if (lv.get("client_lag_p99_ms") or 0) > limit_ms]
    return min(over) if over else None


# --- level summaries -----------------------------------------------------------------------------------


def _pct(xs: Sequence[float], q: float) -> float | None:
    v = sorted(x for x in xs if x is not None)
    if not v:
        return None
    pos = q * (len(v) - 1)
    lo = int(pos)
    return round(v[lo] + (pos - lo) * (v[min(lo + 1, len(v) - 1)] - v[lo]), 2)


def _mean(xs: Iterable[float | None]) -> float | None:
    v = [x for x in xs if x is not None]
    return round(sum(v) / len(v), 2) if v else None


def smi_summary(rows: Sequence[dict]) -> dict[str, dict]:
    """Per GPU ("0", "1", …) over one level's nvidia-smi rows: util means, SM / memory clock p50 and min,
    power p50 / max, and the share of samples with a throttle reason (gpu_idle aside), overall and per
    reason."""
    by_gpu: dict[int, list[dict]] = {}
    for r in rows:
        by_gpu.setdefault(r["gpu_id"], []).append(r)
    out = {}
    for g, rs in sorted(by_gpu.items(), key=lambda kv: (kv[0] is None, kv[0])):
        masks = [r["throttle"] for r in rs if r.get("throttle") is not None]
        busy = [m & ~IDLE_BIT for m in masks]
        reasons: dict[str, float] = {}
        for bit, name in THROTTLE_BITS.items():
            if bit != IDLE_BIT and any(m & bit for m in busy):
                reasons[name] = round(sum(1 for m in busy if m & bit) / len(busy), 3)
        sm = [r["sm_clock_mhz"] for r in rs]
        out[str(g)] = {
            "name": rs[0].get("name"),
            "uuid": rs[0].get("uuid"),
            "samples": len(rs),
            "util_gpu_mean": _mean(r["util_gpu"] for r in rs),
            "util_mem_mean": _mean(r["util_mem"] for r in rs),
            "sm_clock_mhz_p50": _pct(sm, 0.5),
            "sm_clock_mhz_min": min((x for x in sm if x is not None), default=None),
            "sm_clock_max_mhz": rs[0].get("sm_clock_max_mhz"),
            "mem_clock_mhz_p50": _pct([r["mem_clock_mhz"] for r in rs], 0.5),
            "power_w_p50": _pct([r["power_w"] for r in rs], 0.5),
            "power_w_max": max((r["power_w"] for r in rs if r["power_w"] is not None), default=None),
            "throttle_share": round(sum(1 for m in busy if m) / len(busy), 3) if busy else None,
            "throttle_reasons": reasons,
        }
    return out


def host_summary(rows: Sequence[dict]) -> dict:
    """Engine and client CPU % (p50 / p95 / max of the per-second sums, max of the busiest process) and the
    largest RSS of one level's process rows. {} without rows."""
    if not rows:
        return {}
    out: dict = {"samples": len(rows)}
    for side in ("engine", "client"):
        cpu = [r[f"{side}_cpu_pct"] for r in rows]
        out |= {
            f"{side}_cpu_pct_p50": _pct(cpu, 0.5),
            f"{side}_cpu_pct_p95": _pct(cpu, 0.95),
            f"{side}_cpu_pct_max": max(cpu),
            f"{side}_cpu_top_pct_max": max(r[f"{side}_cpu_max_pct"] for r in rows),
            f"{side}_rss_gb_max": max(r[f"{side}_rss_gb"] for r in rows),
        }
    return out


# --- the experiment key --------------------------------------------------------------------------------

TELEMETRY_DEFAULTS = {"interval_s": 1.0, "noise_gate": True, "idle_util_max_pct": 5.0, "idle_s": 5.0}


def telemetry_settings(value) -> dict | None:
    """Experiment key `telemetry` (plan param VALIDATE_TELEMETRY) → settings, or None = off (every earlier
    run). true / {} = the defaults; a dict overrides TELEMETRY_DEFAULTS keys (unknown keys are an error)."""
    if value is None or value is False:
        return None
    if value is True:
        value = {}
    if not isinstance(value, dict):
        raise ValueError(f"telemetry: expected true/false or a mapping, got {value!r}")
    extra = sorted(set(value) - set(TELEMETRY_DEFAULTS))
    if extra:
        raise ValueError(f"telemetry: unknown keys {extra} (known: {sorted(TELEMETRY_DEFAULTS)})")
    out = {**TELEMETRY_DEFAULTS, **value}
    for k in ("interval_s", "idle_s"):
        if float(out[k]) <= 0:
            raise ValueError(f"telemetry.{k} must be > 0, got {out[k]}")
    if not isinstance(out["noise_gate"], bool):
        raise ValueError(f"telemetry.noise_gate must be true or false, got {out['noise_gate']!r}")
    return out


def in_window(rows: Sequence[dict], start: float | None, end: float | None) -> list[dict]:
    """Rows whose "t" (perf_counter) lies in the measured window; every row when the window is unknown."""
    if start is None or end is None:
        return list(rows)
    return [r for r in rows if start <= r["t"] <= end]

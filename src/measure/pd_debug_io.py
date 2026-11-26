"""Run the PD debug matrix (session 16b, docs/notes/18): one fresh prefill + decode pair per variant, probed
through the router, stopped, cleaned up; one variant's crash never stops the others.

    records = run_matrix(variants(spec), probe_settings(spec), out_dir, make_set=..., deadline=...)

Per variant, in out_dir/<name>/: the engines' and router's logs (made by the ReplicaSet), requests.jsonl (one
line per probe request: phase, ok, error, ttft_s, total_s), result.json (the record: ready, phases, log scan,
socket counts, cleanup). At the end (and after every variant, so a stop leaves a partial one): summary.json +
summary.md (domain.summary_table). A variant with a result.json is not run again (resume).

Probe phases (domain.PROBE_DEFAULTS): `sequential` (one request after another; the first may be slow), `c<N>`
(waves of N concurrent requests: N caps the in-flight PD requests), `rate` (open loop, rate_rps for rate_s),
and `restart` (variants with restart_decode, only after a failure: the decode alone is restarted, then
sequential requests again: does re-registration clear SGLang's failed-session mark?).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path

import httpx

from measure.pd_debug import (
    body,
    classify_stream,
    phase_summary,
    scan_log,
    summary_table,
    tcp_states,
    verdict,
    wave_kinds,
)

LEFTOVER_PATTERN = "sglang.launch_server|sglang::|cli.route"  # what _lib.sh cleanup_engines kills
MIN_VARIANT_S = 240  # do not start a variant with less time than this before the deadline


# ---- one request / one phase ------------------------------------------------------------------------------


def _first_content(line: str) -> bool:
    if not line.startswith("data:") or "content" not in line:
        return False
    try:
        chunk = json.loads(line[5:])
    except json.JSONDecodeError:
        return False
    return any((c.get("delta") or {}).get("content") for c in chunk.get("choices") or [])


async def send(http: httpx.AsyncClient, url: str, req: dict, timeout_s: float, t0: float) -> dict:
    """One streamed chat request → {t, ok, error, ttft_s (first content token), total_s, chunks}."""
    t = time.perf_counter()
    lines: list[str] = []
    ttft = None
    status = 0
    try:
        async with http.stream("POST", url + "/v1/chat/completions", json=req, timeout=timeout_s) as resp:
            status = resp.status_code
            if status != 200:
                lines = [(await resp.aread()).decode(errors="replace")]
            else:
                async for line in resp.aiter_lines():
                    if ttft is None and _first_content(line):
                        ttft = time.perf_counter() - t
                    lines.append(line)
        ok, err, n = classify_stream(status, lines)
    except Exception as e:  # timeouts, refused, reset: the request failed, the probe goes on
        ok, err, n = False, f"{type(e).__name__}: {e}"[:300], 0
    return {
        "t": round(t - t0, 3),
        "ok": ok,
        "error": err,
        "ttft_s": None if ttft is None else round(ttft, 3),
        "total_s": round(time.perf_counter() - t, 3),
        "chunks": n,
    }


class Prober:
    """The probe phases of one variant against one router URL; every request goes to requests.jsonl."""

    def __init__(self, url: str, settings: dict, log_path: Path):
        self.url, self.s, self.log_path = url, settings, log_path
        self.t0 = time.perf_counter()
        self.i = 0  # global request id: every prompt is unique (no prefix-cache hit between requests)

    async def _one(self, http, phase: str, long: bool, timeout_s: float) -> dict:
        self.i += 1
        rec = {"phase": phase, "id": self.i, "long": long}
        rec |= await send(http, self.url, body(self.i, long, self.s), timeout_s, self.t0)
        with self.log_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec

    async def sequential(self, http, phase: str = "sequential") -> list[dict]:
        n = self.s["sequential"]
        out = []
        for k in range(n):  # the last one is long when there are 3+: a long transfer alone
            timeout = self.s["first_timeout_s"] if k == 0 else self.s["timeout_s"]
            out.append(await self._one(http, phase, n >= 3 and k == n - 1, timeout))
        return out

    async def wave(self, http, phase: str, n: int) -> list[dict]:
        kinds = wave_kinds(n, self.s["long_share"])
        return list(await asyncio.gather(*(self._one(http, phase, k, self.s["timeout_s"]) for k in kinds)))

    async def rate(self, http) -> list[dict]:
        n = max(1, int(self.s["rate_rps"] * self.s["rate_s"]))
        kinds = wave_kinds(n, self.s["long_share"])
        tasks = []
        start = time.perf_counter()
        for k, long in enumerate(kinds):  # open loop: the next request does not wait for the last one
            await asyncio.sleep(max(0.0, start + k / self.s["rate_rps"] - time.perf_counter()))
            tasks.append(asyncio.create_task(self._one(http, "rate", long, self.s["timeout_s"])))
        return list(await asyncio.gather(*tasks))

    async def all_phases(self, phases: dict, deadline: float) -> str | None:
        """sequential, c<N> per level, rate → phases[name] = phase_summary; stops at the deadline (returns
        why)."""
        levels = self.s["levels"]
        plan: list[tuple[str, Callable]] = [("sequential", lambda h: self.sequential(h))]
        for j, n in enumerate(levels):
            waves = self.s["last_level_waves"] if j == len(levels) - 1 else self.s["waves"]

            async def run_level(h, n=n, waves=waves):
                out = []
                for _ in range(waves):
                    out += await self.wave(h, f"c{n}", n)
                return out

            plan.append((f"c{n}", run_level))
        plan.append(("rate", lambda h: self.rate(h)))
        limits = httpx.Limits(max_connections=max(levels) * 2 + 64, max_keepalive_connections=32)
        async with httpx.AsyncClient(limits=limits) as http:
            for name, fn in plan:
                left = deadline - time.monotonic()
                if left <= 1:
                    return f"variant time bound reached before {name}"
                try:
                    phases[name] = phase_summary(await asyncio.wait_for(fn(http), left))
                except TimeoutError:
                    return f"variant time bound reached in {name}"
        return None

    async def restart_check(self, phases: dict) -> None:
        async with httpx.AsyncClient() as http:
            phases["restart"] = phase_summary(await self.sequential(http, "restart"))


# ---- sockets, sysctl, cleanup ---------------------------------------------------------------------------


def read_net(proc: Path = Path("/proc")) -> dict:
    """Socket states (tcp + tcp6) and the ephemeral-port settings; {} pieces when /proc is not there."""
    out: dict = {}
    text = ""
    for f in ("net/tcp", "net/tcp6"):
        try:
            text += "\n".join((proc / f).read_text().splitlines()[1:]) + "\n"
        except OSError:
            pass
    if text.strip():
        out["tcp"] = tcp_states("header\n" + text)
    for key in ("net/ipv4/ip_local_port_range", "net/ipv4/tcp_tw_reuse", "net/ipv4/tcp_fin_timeout"):
        try:
            out[key.rsplit("/", 1)[1]] = (proc / "sys" / key).read_text().strip()
        except OSError:
            out[key.rsplit("/", 1)[1]] = None
    return out


def try_sysctl(settings: dict[str, str], proc: Path = Path("/proc")) -> dict[str, str]:
    """Write each /proc/sys/<key> (e.g. net/ipv4/ip_local_port_range = "1024 65535"); per key "ok" or the
    error
    (the Modal gVisor sandbox may refuse: that is a result too)."""
    out = {}
    for key, value in settings.items():
        try:
            (proc / "sys" / key).write_text(str(value))
            out[key] = "ok"
        except OSError as e:
            out[key] = f"{type(e).__name__}: {e}"[:200]
    return out


class NetSampler:
    """Max socket count per state every interval_s while the probes run (background thread)."""

    def __init__(self, interval_s: float = 5.0, read: Callable[[], dict] = read_net):
        self.interval_s, self.read = interval_s, read
        self.max: dict[str, int] = {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _sample(self) -> None:
        for k, v in (self.read().get("tcp") or {}).items():
            self.max[k] = max(self.max.get(k, 0), v)

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.interval_s)

    def __enter__(self) -> NetSampler:
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join(timeout=10)


def _environ(pid: int) -> bytes:
    try:
        return Path(f"/proc/{pid}/environ").read_bytes()
    except OSError:
        return b""


def leftovers(pattern: str = LEFTOVER_PATTERN) -> list[str]:
    """This session's processes still matching pattern (`pgrep -af`, Linux: "<pid> <command line>"), this
    process and its parent excluded. Only processes whose environment carries our SESSION_ID count (like
    _lib.sh kill_own): on a shared box (2026-11-27) a box-wide match killed another team's vLLM.
    No SESSION_ID: nothing is ours."""
    sid = os.environ.get("SESSION_ID")
    if not sid:
        return []
    try:
        r = subprocess.run(["pgrep", "-af", pattern], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return []
    mine = {str(os.getpid()), str(os.getppid())}
    tag = f"SESSION_ID={sid}".encode()
    lines = [ln for ln in r.stdout.splitlines() if ln and ln.split()[0] not in mine and "pgrep" not in ln]
    return [ln for ln in lines if tag in _environ(int(ln.split()[0])).split(b"\0")]


def kill_leftovers(
    wait_gpu: Callable[[], list[dict]] | None = None, timeout_s: float = 60, pattern: str = LEFTOVER_PATTERN
) -> dict:
    """Between variants (real runs only): kill what this session's ReplicaSet left (like _lib.sh
    cleanup_engines), then wait until every GPU's used memory is below 1 GB. Returns what was found and the
    GPU memory."""
    before = leftovers(pattern)
    for (
        line
    ) in before:  # by pid (not pkill -f): never this process or its parents, whatever their command line
        with contextlib.suppress(OSError, ValueError):
            os.kill(int(line.split()[0]), signal.SIGKILL)
    if before:
        time.sleep(2)
    out: dict = {"killed": before, "left": leftovers(pattern)}
    if wait_gpu is not None:
        end = time.monotonic() + timeout_s
        while True:
            try:
                mem = [round(g["mem_used_gb"], 2) for g in wait_gpu()]
            except Exception as e:  # no NVML: say so, do not block
                out["gpu_mem_gb"] = f"{type(e).__name__}"
                break
            out["gpu_mem_gb"] = mem
            if all(m < 1.0 for m in mem) or time.monotonic() > end:
                break
            time.sleep(2)
    return out


def module_check(python: str, module: str) -> str | None:
    """None when `python -c 'import torch, <module>'` works, else the last error line (e.g. nixl missing)."""
    try:
        r = subprocess.run([python, "-c", f"import torch, {module}"], capture_output=True, text=True,
                           timeout=180)  # fmt: skip
    except (OSError, subprocess.SubprocessError) as e:
        return f"{type(e).__name__}: {e}"
    return None if r.returncode == 0 else (r.stderr.strip().splitlines() or ["import failed"])[-1][:300]


# ---- one variant / the matrix ---------------------------------------------------------------------------


def _scan_logs(vdir: Path) -> dict:
    out = {}
    for p in sorted(vdir.glob("*.server.log")):
        try:
            out[p.name] = scan_log(p.read_text(errors="replace"))
        except OSError:
            pass
    return out


def run_variant(v: dict, settings: dict, vdir: Path, make_set: Callable, net: bool = True) -> dict:
    """Start the pair, probe, maybe restart the decode, stop. Never raises: errors land in the record."""
    rec: dict = {
        "name": v["name"],
        "why": v.get("why", ""),
        "replicas": v["replicas"],
        "engine_args": v["engine_args"],
        "ready": False,
        "phases": {},
    }
    vdir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    try:
        rs = make_set(v, vdir)
        rec["engine_cmd"] = [" ".join(c) for c in rs.command]
        with rs:
            rs.wait_ready(settings["ready_timeout_s"], smoke=False)
            rec["ready"], rec["ready_s"] = True, round(time.monotonic() - t0, 1)
            prober = Prober(rs.base_url, settings, vdir / "requests.jsonl")
            rec["net_before"] = read_net() if net else {}
            sampler = NetSampler(read=read_net if net else dict)
            with sampler:
                why = asyncio.run(
                    prober.all_phases(rec["phases"], time.monotonic() + settings["variant_timeout_s"])
                )
            rec["net_max"], rec["net_after"] = sampler.max, (read_net() if net else {})
            if why:
                rec["error"] = why
            failed = any(p["errors"] for p in rec["phases"].values())
            if v.get("restart_decode") and failed:
                d = rs.spec["roles"].index("decode")
                rs.restart(d, settings["ready_timeout_s"])
                asyncio.run(prober.restart_check(rec["phases"]))
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"[-800:]
    rec["logs"] = _scan_logs(vdir)
    rec["wall_s"] = round(time.monotonic() - t0, 1)
    rec["verdict"] = verdict(rec)
    return rec


def write_summary(records: list[dict], out_dir: Path, extra: dict | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps({**(extra or {}), "variants": records}, indent=2) + "\n")
    lines = ["# PD debug matrix (note 18)", "", summary_table(records), ""]
    for r in records:
        firsts = {k: s["first_error"] for k, s in (r.get("logs") or {}).items() if s.get("first_error")}
        if not firsts and not r.get("error"):
            continue
        lines.append(f"## {r['name']}: {r.get('verdict', verdict(r))}")
        if r.get("error"):
            lines.append(f"- run error: `{r['error'][:300]}`")
        for log, first in firsts.items():
            lines.append(f"- {log} first error: `{first[:300]}`")
            for b in r["logs"][log]["before_first_error"]:
                lines.append(f"    - before: `{b[:200]}`")
        if r.get("net_max"):
            lines.append(f"- sockets (max while probing): {r['net_max']}")
        lines.append("")
    if extra:
        lines += ["## Container", "", "```", json.dumps(extra, indent=2), "```", ""]
    (out_dir / "summary.md").write_text("\n".join(lines))


def run_matrix(
    variants: list[dict],
    settings: dict,
    out_dir: Path,
    make_set: Callable,
    deadline: float | None = None,
    cleanup: Callable[[], dict] | None = None,
    check_module: Callable[[str], str | None] | None = None,
    net: bool = True,
    extra: dict | None = None,
    min_variant_s: float = MIN_VARIANT_S,
) -> list[dict]:
    """Every variant in order (resume: one with a result.json is read, not run); `deadline` (epoch s) skips
    the
    ones that no longer fit; `cleanup` runs after each variant (kill leftovers, wait for GPU memory);
    `check_module` skips a variant whose needs_module does not import. Writes the summary after each one."""
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    for v in variants:
        vdir = out_dir / v["name"]
        done = vdir / "result.json"
        if done.exists():
            records.append(json.loads(done.read_text()))
            continue
        if deadline is not None and time.time() > deadline - min_variant_s:
            rec = {"name": v["name"], "why": v.get("why", ""), "skipped": "deadline"}
        elif v.get("needs_module") and check_module and (err := check_module(v["needs_module"])):
            rec = {"name": v["name"], "why": v.get("why", ""), "skipped": f"{v['needs_module']}: {err}"}
        else:
            print(f"[pd-debug] {v['name']}: start", flush=True)
            try:
                rec = run_variant(v, settings, vdir, make_set, net=net)
            except BaseException as e:  # never let one variant end the matrix (KeyboardInterrupt aside)
                if isinstance(e, KeyboardInterrupt):
                    raise
                rec = {"name": v["name"], "error": f"{type(e).__name__}: {e}"[-800:], "phases": {}}
            if cleanup is not None:
                try:
                    rec["cleanup"] = cleanup()
                except Exception as e:
                    rec["cleanup"] = {"error": f"{type(e).__name__}: {e}"}
        rec["verdict"] = verdict(rec)
        print(f"[pd-debug] {v['name']}: {rec['verdict']}", flush=True)
        if not rec.get("skipped"):  # a skipped variant may run on a resume with more time
            vdir.mkdir(parents=True, exist_ok=True)
            done.write_text(json.dumps(rec, indent=2) + "\n")
        records.append(rec)
        write_summary(records, out_dir, extra)
    write_summary(records, out_dir, extra)
    return records

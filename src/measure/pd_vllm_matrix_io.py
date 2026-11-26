"""vLLM PD debug matrix, the outside-world side (plan pd-debug-vllm, note 19): GPU link probe, one prefill
+ decode pair per variant (measure.replicas.ReplicaSet), a small load generator through the router,
NIXL metrics, log scanning, and the verdict files after EVERY variant (a crash later keeps what was learned).

    results = run_matrix(base_spec, variants, preset, python, model_path, engine_args, out_dir, stages=…)

Per variant (out_dir/<variant>/): replica0-prefill.server.log, replica1-decode.server.log, router.server.log,
requests.router.jsonl, requests.<stage>.jsonl (one line per client request), metrics<i>.txt (the engines'
vllm:nixl_* series), result.json. Top level: probe.json (+ p2p_probe.py), verdict.json, verdict.md.
Isolation: each variant runs in its own try (an exception = that variant's error), its engines are stopped as
process groups by ReplicaSet, then this session's leftovers are killed (by pid, not in a dry run) and the
GPUs must show < 1 GiB used before the next start. Ports move by +10 per variant
(no TIME_WAIT / stale-listener clash).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import subprocess
import time
import uuid
from collections.abc import Callable
from pathlib import Path

import httpx

from gateway.policies import replica_spec
from measure.engine import EngineError
from measure.pd_vllm_matrix import (
    DEFAULT_PROMPT_TOKENS,
    DEFAULT_STAGES,
    first_error,
    kv_metrics,
    log_throughputs,
    parse_prom,
    prompt_tokens,
    router_stats,
    stage_passed,
    summarize_stage,
    table,
    variant_spec,
    verdict,
)
from measure.replicas import ReplicaSet

PORT_STEP = 10  # side channel / bootstrap ports of variant k: base + PORT_STEP * k
WORDS = ("data user model system query result value table index cache token batch queue server field record "
         "stream answer report window").split()  # fmt: skip

PROBE_PY = r'''"""GPU link probe (pd-debug-vllm): peer access, copy GB/s, CUDA IPC. Prints PROBE <json>."""
import json, time

out = {}


def bw(fn, size, reps=5):
    import torch
    fn()
    torch.cuda.synchronize(0); torch.cuda.synchronize(1)
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize(0); torch.cuda.synchronize(1)
    return round(size * reps / (time.perf_counter() - t) / 1e9, 2)


def child(q, r):
    try:
        import torch
        t = q.get(timeout=60)  # a cuda:0 tensor opened through a CUDA IPC handle (NIXL cuda_ipc needs this)
        same = int(t.sum().item()) == 7 * (1 << 20)
        cross = int(t.to("cuda:1").sum().item()) == 7 * (1 << 20)
        r.put({"ok": same and cross, "same_device_read": same, "copy_to_gpu1": cross})
    except Exception as e:
        r.put({"ok": False, "error": f"{type(e).__name__}: {e}"[:500]})


def main():
    import importlib.metadata as m
    import torch
    out["torch"], out["cuda"] = torch.__version__, torch.version.cuda
    out["devices"] = torch.cuda.device_count()
    pkgs = ("nixl", "nixl-cu13", "nixl-cu12", "mooncake-transfer-engine-cuda13", "mooncake-transfer-engine")
    for p in pkgs:
        try:
            out.setdefault("packages", {})[p] = m.version(p)
        except m.PackageNotFoundError:
            pass
    if out["devices"] < 2:
        return
    out["can_access_peer_0_1"] = torch.cuda.can_device_access_peer(0, 1)
    out["can_access_peer_1_0"] = torch.cuda.can_device_access_peer(1, 0)
    size = 256 << 20
    x = torch.ones(size, dtype=torch.uint8, device="cuda:0")
    y = torch.empty(size, dtype=torch.uint8, device="cuda:1")
    h = torch.empty(size, dtype=torch.uint8, pin_memory=True)
    out["gpu0_to_gpu1_GBps"] = bw(lambda: y.copy_(x), size)
    out["gpu0_to_host_GBps"] = bw(lambda: h.copy_(x), size)
    out["host_to_gpu1_GBps"] = bw(lambda: y.copy_(h), size)
    ctx = torch.multiprocessing.get_context("spawn")
    q, r = ctx.Queue(), ctx.Queue()
    p = ctx.Process(target=child, args=(q, r))
    p.start()
    t = torch.full((1 << 20,), 7, dtype=torch.uint8, device="cuda:0")
    q.put(t)
    try:
        out["cuda_ipc"] = r.get(timeout=90)
    except Exception as e:
        out["cuda_ipc"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    p.join(10)
    if p.is_alive():
        p.kill()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"[:800]
    print("PROBE " + json.dumps(out), flush=True)
'''


def _run(cmd: list[str], timeout_s: float, run: Callable = subprocess.run) -> str:
    try:
        p = run(cmd, capture_output=True, text=True, timeout=timeout_s)
        return ((p.stdout or "") + (p.stderr or "")).strip()[-4000:]
    except Exception as e:  # no nvidia-smi, timeout, …: say so, never fail the matrix
        return f"{type(e).__name__}: {e}"


def probe_gpus(python: str, out_dir: Path, run: Callable = subprocess.run, timeout_s: float = 180) -> dict:
    """How the two GPUs are linked inside this container: nvidia-smi topology (-m, P2P read / write) and a
    torch
    probe in the engine's python (peer access, GPU0→GPU1 / host copy GB/s, CUDA IPC across processes)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    res: dict = {
        "topo_m": _run(["nvidia-smi", "topo", "-m"], 30, run),
        "topo_p2p_read": _run(["nvidia-smi", "topo", "-p2p", "r"], 30, run),
        "topo_p2p_write": _run(["nvidia-smi", "topo", "-p2p", "w"], 30, run),
    }
    script = out_dir / "p2p_probe.py"
    script.write_text(PROBE_PY)
    text = _run([python, str(script)], timeout_s, run)
    line = next((x for x in reversed(text.splitlines()) if x.startswith("PROBE ")), None)
    try:
        res["torch"] = json.loads(line[6:]) if line else {"error": text[-1500:]}
    except ValueError:
        res["torch"] = {"error": text[-1500:]}
    (out_dir / "probe.json").write_text(json.dumps(res, indent=2) + "\n")
    return res


def prompt_text(i: int, tokens: int, nonce: str) -> str:
    """~`tokens` tokens of filler (one common word ≈ one Qwen3 token), unique per request (no prefix-cache
    hit)."""
    words = [WORDS[(i * 7 + k * 3) % len(WORDS)] for k in range(max(1, tokens - 24))]
    return f"Request {nonce}-{i}. Summarize the following list in one sentence.\n" + " ".join(words)


async def one_request(client: httpx.AsyncClient, i: int, tokens: int, nonce: str, max_tokens: int,
                      timeout_s: float) -> dict:  # fmt: skip
    """One streamed chat request: ok, status, ttft_s (first content), total_s, tokens, error (HTTP status +
    body,
    an SSE error event, finish_reason "error", no tokens, timeout)."""
    body = {
        "model": "default",
        "messages": [{"role": "user", "content": prompt_text(i, tokens, nonce)}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
    }
    rec: dict = {"i": i, "prompt_tokens": tokens, "ok": False, "status": None, "ttft_s": None}
    rec.update(total_s=None, tokens=0, error=None)
    t0 = time.perf_counter()
    try:
        async with asyncio.timeout(timeout_s):
            async with client.stream("POST", "/v1/chat/completions", json=body) as resp:
                rec["status"] = resp.status_code
                if resp.status_code != 200:
                    raw = await resp.aread()
                    rec["error"] = f"HTTP {resp.status_code}: {raw[:300].decode(errors='replace')}"
                else:
                    async for line in resp.aiter_lines():
                        if not line.startswith("data: ") or line.strip() == "data: [DONE]":
                            continue
                        try:
                            ev = json.loads(line[6:])
                        except ValueError:
                            continue
                        if ev.get("error"):
                            rec["error"] = f"stream error: {str(ev['error'])[:300]}"
                            break
                        for c in ev.get("choices") or []:
                            if c.get("finish_reason") == "error":
                                rec["error"] = "finish_reason error (KV load failed?)"
                            if (c.get("delta") or {}).get("content"):
                                if rec["ttft_s"] is None:
                                    rec["ttft_s"] = round(time.perf_counter() - t0, 4)
                                rec["tokens"] += 1
        if rec["error"] is None and rec["tokens"] == 0:
            rec["error"] = "no tokens"
        rec["ok"] = rec["error"] is None
    except TimeoutError:
        rec["error"] = f"timeout after {timeout_s:.0f} s"
    except httpx.HTTPError as e:
        rec["error"] = f"{type(e).__name__}: {e}"[:300]
    rec["total_s"] = round(time.perf_counter() - t0, 4)
    return rec


async def run_stage(base_url: str, stage: dict, start_i: int, lengths: list[int], max_tokens: int,
                    timeout_s: float) -> list[dict]:  # fmt: skip
    """Closed loop (concurrency + n; concurrency 1 stops at the first failure) or open loop (rate +
    duration_s)."""
    nonce = uuid.uuid4().hex[:8]
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    async with httpx.AsyncClient(base_url=base_url, timeout=None, limits=limits) as client:

        def req(i: int):
            return one_request(client, i, prompt_tokens(i, lengths), nonce, max_tokens, timeout_s)

        if "n" in stage:
            n, conc = int(stage["n"]), int(stage["concurrency"])
            if conc == 1:
                out = []
                for i in range(start_i, start_i + n):
                    out.append(await req(i))
                    if not out[-1]["ok"]:
                        break
                return out
            sem = asyncio.Semaphore(conc)

            async def guarded(i):
                async with sem:
                    return await req(i)

            return list(await asyncio.gather(*(guarded(i) for i in range(start_i, start_i + n))))
        rate, dur = float(stage["rate"]), float(stage["duration_s"])
        t0, tasks, k = time.perf_counter(), [], 0
        while k / rate < dur:
            await asyncio.sleep(max(0.0, t0 + k / rate - time.perf_counter()))
            tasks.append(asyncio.ensure_future(req(start_i + k)))
            k += 1
        return list(await asyncio.gather(*tasks))


def _jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(errors="replace").splitlines():
        with contextlib.suppress(ValueError):
            out.append(json.loads(line))
    return out


def run_variant(
    name: str,
    spec: dict,
    preset: dict,
    python: str,
    model_path: str,
    engine_args: dict,
    out_dir: Path,
    stages: list[dict] = DEFAULT_STAGES,
    lengths: list[int] = DEFAULT_PROMPT_TOKENS,
    max_tokens: int = 32,
    ready_timeout_s: float = 600,
    request_timeout_s: float = 90,
    deadline: float | None = None,
    replica_set: Callable = ReplicaSet,
    fetch: Callable = httpx.get,
) -> dict:
    """Start the pair, smoke, run the stages (stop at the first stage below MIN_OK), read metrics + logs.
    Never raises: every failure ends up in the result (error, started, smoke_ok, stages)."""
    vdir = out_dir / name
    vdir.mkdir(parents=True, exist_ok=True)
    res: dict = {"name": name, "spec": spec, "engine_args": engine_args, "started": False, "smoke_ok": False,
                 "stages": [], "error": None}  # fmt: skip
    t0 = time.monotonic()
    metrics: list[dict] = []
    try:
        with replica_set(preset, python, model_path, vdir, spec, engine_args) as rs:
            res["command"] = [" ".join(c) for c in rs.command]
            end = time.monotonic() + ready_timeout_s
            for i, e in enumerate(rs.engines):
                try:
                    e.wait_ready(max(1.0, end - time.monotonic()))
                except EngineError as err:
                    raise EngineError(f"replica {i} ({spec['roles'][i]}) did not start: {err}") from err
            rs.router.wait_ready(30)
            res["started"], res["ready_s"] = True, round(time.monotonic() - t0, 1)
            rs.smoke(timeout_s=min(120.0, request_timeout_s))
            res["smoke_ok"] = True
            failed, i0 = False, 0
            for st in stages:
                if failed or (deadline is not None and time.time() > deadline):
                    why = "earlier stage failed" if failed else "deadline"
                    res["stages"].append({"stage": st["name"], "skipped": why, "n": 0, "ok": 0, "failed": 0})
                    continue
                rows = asyncio.run(run_stage(rs.base_url, st, i0, lengths, max_tokens, request_timeout_s))
                i0 += len(rows) + 1000
                (vdir / f"requests.{st['name']}.jsonl").write_text(
                    "".join(json.dumps(r) + "\n" for r in rows)
                )
                summary = summarize_stage(st["name"], rows)
                res["stages"].append(summary)
                print(f"[pd-matrix] {name} {st['name']}: {summary['ok']}/{summary['n']} ok, "
                      f"TTFT p50 {summary['ttft_p50_s']} s", flush=True)  # fmt: skip
                failed = not stage_passed(summary)
            for i, e in enumerate(rs.engines):
                try:
                    text = fetch(e.base_url + "/metrics", timeout=10).text
                except Exception as err:
                    text = f"# metrics unavailable: {err}"
                keep = [x for x in text.splitlines() if "nixl" in x or "mooncake" in x or "unavailable" in x]
                (vdir / f"metrics{i}.txt").write_text("".join(x + "\n" for x in keep))
                metrics.append(parse_prom(text))
    except Exception as e:
        res["error"] = f"{type(e).__name__}: {e}"[-2000:]
    res["wall_s"] = round(time.monotonic() - t0, 1)
    res["kv"] = kv_metrics(metrics) if metrics else None
    res["router"] = router_stats(_jsonl(vdir / "requests.router.jsonl"))
    res["log_errors"], res["log_kv_mbps"] = {}, []
    for log in sorted(vdir.glob("*.server.log")):
        text = log.read_text(errors="replace")
        res["log_errors"][log.name] = first_error(text)
        res["log_kv_mbps"] += log_throughputs(text)
    if res["error"] is None:  # the first request-level error, when the engines themselves raised nothing
        res["error"] = next((s.get("first_error") for s in res["stages"] if s.get("first_error")), None)
    res["verdict"] = verdict(res)
    (vdir / "result.json").write_text(json.dumps(res, indent=2) + "\n")
    return res


def wait_gpus_free(run: Callable = subprocess.run, timeout_s: float = 90, below_mib: int = 1024) -> bool:
    """True once every GPU shows < below_mib MiB used (engines from the last variant are really gone)."""
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        text = _run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], 15, run)
        try:
            if all(int(x) < below_mib for x in text.split()):
                return True
        except ValueError:
            return False  # no nvidia-smi: nothing to wait for
        time.sleep(3)
    return False


def cleanup(dry: bool, run: Callable = subprocess.run) -> None:
    """Kill what a crashed variant of this session left (vLLM API servers, EngineCore workers, the router),
    by pid and SESSION_ID, never `pkill -f` box-wide (shared box incident 2026-11-27)."""
    if dry:
        return
    from measure import pd_debug_io

    pd_debug_io.kill_leftovers(pattern="vllm.entrypoints|VLLM::|cli.route")
    wait_gpus_free(run)


def write_summary(out_dir: Path, results: list[dict], stages: list[dict], probe: dict | None) -> None:
    names = [s["name"] for s in stages]
    lite = [{k: v for k, v in r.items() if k not in ("command",)} for r in results]
    (out_dir / "verdict.json").write_text(json.dumps({"probe": probe, "variants": lite}, indent=2) + "\n")
    torch = (probe or {}).get("torch") or {}
    head = [
        "# vLLM PD debug matrix (plan pd-debug-vllm, note 19)\n",
        f"GPU link: peer access 0->1 {torch.get('can_access_peer_0_1')}, GPU0->GPU1 copy "
        f"{torch.get('gpu0_to_gpu1_GBps')} GB/s, CUDA IPC across processes "
        f"{(torch.get('cuda_ipc') or {}).get('ok')}, packages {torch.get('packages')}\n",
        "",
        table(results, names),
        "\nverdict: works · works (partial: deadline) · degrades (fails under load) · "
        "broken (sequential fails) · no kv path (smoke failed) · "
        "no start · not run. KV GB/s = vllm:nixl bytes / transfer seconds (NIXL only). "
        "Details: <variant>/result.json.",
    ]
    (out_dir / "verdict.md").write_text("\n".join(head) + "\n")


def run_matrix(
    base_spec: dict,
    variants: dict[str, dict],
    preset: dict,
    python: str,
    model_path: str,
    engine_args: dict,
    out_dir: Path,
    stages: list[dict] = DEFAULT_STAGES,
    lengths: list[int] = DEFAULT_PROMPT_TOKENS,
    max_tokens: int = 32,
    ready_timeout_s: float = 600,
    request_timeout_s: float = 90,
    deadline: float | None = None,
    variant_estimate_s: float = 300,
    dry: bool = False,
    probe: bool = True,
    variant_runner: Callable = run_variant,
) -> list[dict]:
    """Every variant in order (dict order = priority); a variant that no longer fits before `deadline` is
    'not run'. verdict.json / verdict.md are rewritten after each variant."""
    out_dir.mkdir(parents=True, exist_ok=True)
    probe_res = probe_gpus(python, out_dir) if probe and not dry else {"skipped": "dry run" if dry else "off"}
    results: list[dict] = []
    for k, (name, overrides) in enumerate(variants.items()):
        if deadline is not None and time.time() + variant_estimate_s > deadline:
            results.append({"name": name, "skipped": "deadline", "verdict": "not run"})
            write_summary(out_dir, results, stages, probe_res)
            continue
        print(f"[pd-matrix] variant {k + 1}/{len(variants)}: {name}", flush=True)
        try:
            spec, extra = variant_spec(base_spec, overrides)
            for key, base in (("side_channel_port", 5600), ("bootstrap_port", 8998)):
                spec[key] = int(spec.get(key, base)) + PORT_STEP * k
            spec = replica_spec(spec)
            res = variant_runner(
                name, spec, preset, python, model_path, {**engine_args, **extra}, out_dir, stages=stages,
                lengths=lengths, max_tokens=max_tokens, ready_timeout_s=ready_timeout_s,
                request_timeout_s=request_timeout_s, deadline=deadline,
            )  # fmt: skip
        except Exception as e:  # a bad variant spec, or a runner bug: this variant only
            res = {"name": name, "started": False, "error": f"{type(e).__name__}: {e}"[-1500:]}
        res["verdict"] = res.get("verdict") or verdict(res)
        if overrides.get("note"):
            res["note"] = overrides["note"]
        results.append(res)
        print(f"[pd-matrix] {name}: {res.get('verdict')} {(res.get('error') or '')[:200]}", flush=True)
        write_summary(out_dir, results, stages, probe_res)
        cleanup(dry)
    return results

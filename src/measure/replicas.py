"""N copies of one engine, each pinned to its own GPU, behind the replica router (G3 2xL4, note 16).

    with ReplicaSet(preset, python=venv_python, model_path=..., log_dir=run_dir,
                    spec={"n": 2, "policy": "least_loaded"}) as rs:
        rs.wait_ready(timeout_s=900)
        ... talk to rs.base_url (the router) exactly as to one Engine ...

Same interface as Engine (command, base_url, wait_ready, context manager), built from the same Engine class:
replica i = Engine(preset, …, env CUDA_VISIBLE_DEVICES=<gpus[i]>) on its own free port, log
<log_dir>/replica<i>.server.log; the router = Engine of kind "custom" running `python -m cli.route` (this
python), log router.server.log, request log requests.router.jsonl. Start: every replica is launched at once
(they load in parallel), then the router. Stop: router first, then the replicas (each its own process group).
A real engine (kind != custom) needs n visible GPUs: checked before anything starts (fails in seconds).
spec = experiment `replicas:` (gateway.policies.replica_spec).

Policy pd (prefill / decode disaggregation, note 17): replica i also gets its role's SGLang flags
(gateway.policies.role_engine_args: --disaggregation-mode, -transfer-backend, -bootstrap-port on a prefill,
then the spec's role_args) and the spec's engine_env; logs replica<i>-<role>.server.log. Shared flags
(FP8 KV, page size) stay identical on both sides, as SGLang requires. Once all is healthy, wait_ready sends
ONE short request through the router: a broken KV transfer (no TCP transport in the Mooncake wheel, …) then
fails the run in about a minute with both engines' log tails, instead of a 10-minute level of failed requests.
vLLM engines (`"pd_protocol": "vllm"`, note 19): the role flag is --kv-transfer-config (kv_producer on a
prefill, kv_consumer on a decode replica) and each replica also gets its own env
(gateway.policies.role_engine_env: NIXL side channel port + i, VLLM_HOST_IP, Mooncake bootstrap port); the
protocol must match the preset's engine kind.
"""

from __future__ import annotations

import contextlib
import sys
import time
from collections.abc import Callable, Mapping
from pathlib import Path

import httpx

from gateway.policies import replica_spec, role_engine_args, role_engine_env, router_args
from measure.engine import Engine, EngineError

SRC = Path(__file__).resolve().parents[1]
SMOKE = {  # one tiny request through the router (policy pd): proves the prefill → decode KV path
    "model": "default",
    "messages": [{"role": "user", "content": "Reply with one word: ok"}],
    "max_tokens": 4,
    "stream": False,
}


def visible_gpus() -> int:
    from measure.gpu import nvml_read

    return len(nvml_read())


class ReplicaSet:
    def __init__(
        self,
        preset: Mapping,
        python: str,
        model_path: str,
        log_dir: Path,
        spec: Mapping,
        overrides: Mapping | None = None,
        router_python: str = sys.executable,
        gpu_count: Callable[[], int] = visible_gpus,
    ):
        self.spec = replica_spec(dict(spec))
        log_dir = Path(log_dir)
        if preset.get("kind") != "custom":  # the fake engine (tests, dry runs) needs no GPU
            try:
                have = gpu_count()
            except Exception as e:  # no driver / NVML: say so instead of a CUDA error minutes later
                raise EngineError(f"replicas need {self.spec['n']} GPUs, NVML failed: {e}") from e
            if max(self.spec["gpus"]) >= have:
                raise EngineError(f"replicas on GPUs {self.spec['gpus']} but only {have} visible")
        self.engines: list[Engine] = []
        pd = self.spec["policy"] == "pd"
        kind, protocol = preset.get("kind"), self.spec.get("pd_protocol", "sglang")
        if pd and kind in ("sglang", "vllm") and kind != protocol:
            raise EngineError(
                f"pd_protocol {protocol} with a {kind} engine: set replicas.pd_protocol: {kind}"
            )
        for i, gpu in enumerate(self.spec["gpus"]):
            name = f"replica{i}-{self.spec['roles'][i]}" if pd else f"replica{i}"
            args = {**(overrides or {}), **role_engine_args(self.spec, i)}
            env = {"CUDA_VISIBLE_DEVICES": str(gpu), **self.spec.get("engine_env", {}),
                   **role_engine_env(self.spec, i)}  # fmt: skip
            eng = Engine(preset, python, model_path, 0, log_dir / f"{name}.server.log", args, env)
            while eng.port in {e.port for e in self.engines}:  # two free-port draws can collide
                eng = Engine(preset, python, model_path, 0, eng.log_path, args, env)
            self.engines.append(eng)
        ups = [x for e in self.engines for x in ("--upstream", e.base_url)]
        router_py, router_env = router_python, {"PYTHONPATH": str(SRC)}
        router_cmd = [
            router_python, "-m", "cli.route", "--port", "{port}", *ups, *router_args(self.spec),
            "--log", str(log_dir / "requests.router.jsonl"),
        ]  # fmt: skip
        if self.spec.get("router") == "sglang":  # SGLang's own router, from the engine's venv (plan 43b)
            router_py, router_env = python, {}
            router_cmd = [
                python, "-m", "sglang_router.launch_router", "--worker-urls", *self.replica_urls,
                "--policy", "cache_aware", "--host", "127.0.0.1", "--port", "{port}",
            ]  # fmt: skip
        router_preset = {"kind": "custom", "health": "/health", "command": router_cmd}
        self.router = Engine(
            router_preset,
            python=router_py,
            model_path="-",
            port=0,
            log_path=log_dir / "router.server.log",
            env=router_env,
        )
        while self.router.port in {e.port for e in self.engines}:
            self.router = Engine(router_preset, router_py, "-", 0, self.router.log_path, None, router_env)
        self._stack: contextlib.ExitStack | None = None

    @property
    def base_url(self) -> str:
        return self.router.base_url

    @property
    def replica_urls(self) -> list[str]:
        """Base URL of each replica engine, in replica order (their /metrics: measure/prom_io.py)."""
        return [e.base_url for e in self.engines]

    @property
    def command(self) -> list[list[str]]:
        """One command per process (one line each in engine_cmd.txt): replicas with their GPU, then router."""
        gpus, extra = self.spec["gpus"], [f"{k}={v}" for k, v in self.spec.get("engine_env", {}).items()]
        out = [
            ["env", f"CUDA_VISIBLE_DEVICES={g}", *extra,
             *(f"{k}={v}" for k, v in role_engine_env(self.spec, i).items()), *e.command]
            for i, (g, e) in enumerate(zip(gpus, self.engines, strict=True))
        ]  # fmt: skip
        return out + [self.router.command]

    def __enter__(self) -> ReplicaSet:
        stack = contextlib.ExitStack()
        try:  # exits run in reverse: the router stops first, then the replicas
            for e in self.engines:
                stack.enter_context(e)
            stack.enter_context(self.router)
        except BaseException:
            stack.close()
            raise
        self._stack = stack
        return self

    def wait_ready(self, timeout_s: float = 600, smoke: bool = True) -> None:
        """Every replica healthy (they load in parallel, one shared deadline), then the router; policy pd:
        then
        the smoke request (smoke=False leaves it to the caller, e.g. the PD debug matrix, which times it)."""
        deadline = time.monotonic() + timeout_s
        for i, e in enumerate(self.engines):
            try:
                e.wait_ready(max(1.0, deadline - time.monotonic()))
            except EngineError as err:
                raise EngineError(f"replica {i} (GPU {self.spec['gpus'][i]}): {err}") from err
        self.router.wait_ready(max(30.0, deadline - time.monotonic()))
        if self.spec["policy"] == "pd" and smoke:
            self.smoke(timeout_s=max(60.0, deadline - time.monotonic()))

    def smoke(self, timeout_s: float = 120, post: Callable | None = None) -> None:
        """One request through the router must come back 200 (policy pd: prefill → KV transfer → decode)."""
        post = post or httpx.post
        try:
            r = post(self.base_url + "/v1/chat/completions", json=SMOKE, timeout=timeout_s)
            ok, why = r.status_code == 200, f"status {r.status_code}: {r.text[:300]}"
        except httpx.HTTPError as e:
            ok, why = False, f"{type(e).__name__}: {e}"
        if not ok:
            tails = "\n".join(f"--- {e.log_path.name}\n{e._tail(15)}" for e in self.engines)
            raise EngineError(f"pd smoke request through the router failed ({why})\n{tails}")

    def restart(self, i: int, timeout_s: float = 600, suffix: str = "restart") -> None:
        """Stop replica i, start it again on the same port (log <name>-<suffix>.server.log), wait until
        healthy.
        The PD debug matrix restarts only the decode: it re-registers with the prefill, which clears SGLang's
        per-session failure mark (note 18)."""
        eng = self.engines[i]
        eng.__exit__(None, None, None)
        eng.log_path = eng.log_path.with_name(
            eng.log_path.name.replace(".server.log", f"-{suffix}.server.log")
        )
        eng.__enter__()
        eng.wait_ready(timeout_s)

    def __exit__(self, *exc) -> None:
        if self._stack is not None:
            self._stack.close()
            self._stack = None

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
spec = experiment `replicas:` (gateway.domain.replica_spec).
"""

from __future__ import annotations

import contextlib
import sys
import time
from collections.abc import Callable, Mapping
from pathlib import Path

from gateway.domain import replica_spec, router_args
from measure.adapters.engine import Engine, EngineError

SRC = Path(__file__).resolve().parents[2]


def visible_gpus() -> int:
    from measure.adapters.gpu import nvml_read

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
        for i, gpu in enumerate(self.spec["gpus"]):
            eng = Engine(
                preset,
                python=python,
                model_path=model_path,
                port=0,
                log_path=log_dir / f"replica{i}.server.log",
                overrides=overrides,
                env={"CUDA_VISIBLE_DEVICES": str(gpu)},
            )
            while eng.port in {e.port for e in self.engines}:  # two free-port draws can collide
                eng = Engine(
                    preset, python, model_path, 0, eng.log_path, overrides, {"CUDA_VISIBLE_DEVICES": str(gpu)}
                )
            self.engines.append(eng)
        ups = [x for e in self.engines for x in ("--upstream", e.base_url)]
        router_preset = {
            "kind": "custom",
            "health": "/health",
            "command": [
                router_python,
                "-m",
                "cli.route",
                "--port",
                "{port}",
                *ups,
                *router_args(self.spec),
                "--log",
                str(log_dir / "requests.router.jsonl"),
            ],  # fmt: skip
        }
        self.router = Engine(
            router_preset,
            python=router_python,
            model_path="-",
            port=0,
            log_path=log_dir / "router.server.log",
            env={"PYTHONPATH": str(SRC)},
        )
        while self.router.port in {e.port for e in self.engines}:
            self.router = Engine(router_preset, router_python, "-", 0, self.router.log_path, None,
                                 {"PYTHONPATH": str(SRC)})  # fmt: skip
        self._stack: contextlib.ExitStack | None = None

    @property
    def base_url(self) -> str:
        return self.router.base_url

    @property
    def command(self) -> list[list[str]]:
        """One command per process (one line each in engine_cmd.txt): replicas with their GPU, then router."""
        gpus = self.spec["gpus"]
        out = [
            ["env", f"CUDA_VISIBLE_DEVICES={g}", *e.command] for g, e in zip(gpus, self.engines, strict=True)
        ]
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

    def wait_ready(self, timeout_s: float = 600) -> None:
        """Every replica healthy (they load in parallel, one shared deadline), then the router."""
        deadline = time.monotonic() + timeout_s
        for i, e in enumerate(self.engines):
            try:
                e.wait_ready(max(1.0, deadline - time.monotonic()))
            except EngineError as err:
                raise EngineError(f"replica {i} (GPU {self.spec['gpus'][i]}): {err}") from err
        self.router.wait_ready(max(30.0, deadline - time.monotonic()))

    def __exit__(self, *exc) -> None:
        if self._stack is not None:
            self._stack.close()
            self._stack = None

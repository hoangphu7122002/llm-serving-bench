"""Start and stop a serving engine from a preset in config/engines/*.yaml.

    with Engine(preset, python=venv_python, model_path=..., port=0, log_path=run_dir / "server.log") as eng:
        eng.wait_ready(timeout_s=600)
        ... talk to eng.base_url ...

Presets: {kind: sglang | vllm | custom, health: /health, args: {flag: value}, command: [...] (custom)}.
Experiment `engine_args` override preset args. The full command is recorded in engine_cmd.txt.
"""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import time
from collections.abc import Mapping
from pathlib import Path

import httpx

ENTRY = {
    "sglang": ["-m", "sglang.launch_server", "--model-path"],
    "vllm": ["-m", "vllm.entrypoints.openai.api_server", "--model"],
}


class EngineError(RuntimeError):
    pass


def _flags(args: Mapping) -> list[str]:
    out: list[str] = []
    for k, v in args.items():
        if v is None or v is False:
            continue
        if v is True:
            out.append(f"--{k}")
        elif isinstance(v, (list, tuple)):  # nargs flags, e.g. --lora-paths a=/x b=/y
            out += [f"--{k}", *map(str, v)]
        else:
            out += [f"--{k}", str(v)]
    return out


def build_command(
    preset: Mapping, python: str, model_path: str, port: int, overrides: Mapping | None = None
) -> list[str]:
    args = {**preset.get("args", {}), **(overrides or {})}
    if preset["kind"] == "custom":
        return [part.format(port=port, model_path=model_path) for part in preset["command"]] + _flags(args)
    return [
        python,
        *ENTRY[preset["kind"]],
        model_path,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        *_flags(args),
    ]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Engine:
    def __init__(
        self,
        preset: Mapping,
        python: str,
        model_path: str,
        port: int,
        log_path: Path,
        overrides: Mapping | None = None,
        env: Mapping[str, str] | None = None,
    ):
        self.port = port or _free_port()
        self.health = preset.get("health", "/health")
        self.command = build_command(preset, python, model_path, self.port, overrides)
        self.log_path = Path(log_path)
        base = {**os.environ, **(env or {})}
        # the engine's venv bin/ (ninja, nvcc wrappers) must be on PATH: engines JIT-compile kernels by
        # calling these tools, and we start the venv's python directly (docs/notes/01, failure 7)
        base["PATH"] = f"{Path(python).parent}{os.pathsep}{base.get('PATH', '')}"
        self.env = base
        self.process: subprocess.Popen | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self) -> Engine:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = self.log_path.open("w")
        self.process = subprocess.Popen(
            self.command, stdout=self._log, stderr=subprocess.STDOUT, env=self.env, start_new_session=True
        )
        return self

    def _tail(self, n: int = 30) -> str:
        self._log.flush()
        return "\n".join(self.log_path.read_text(errors="replace").splitlines()[-n:])

    def wait_ready(self, timeout_s: float = 600) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise EngineError(f"engine exited with code {self.process.returncode}:\n{self._tail()}")
            try:
                if httpx.get(self.base_url + self.health, timeout=2).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        raise EngineError(f"engine not ready after {timeout_s:.0f} s:\n{self._tail()}")

    def __exit__(self, *exc) -> None:
        if self.process and self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGTERM)  # whole process group: engines fork workers
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait()
        self._log.close()

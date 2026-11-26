"""Start and stop a serving engine from a preset in configs/engines/*.yaml.

    with Engine(preset, python=venv_python, model_path=..., port=0, log_path=run_dir / "server.log") as eng:
        eng.wait_ready(timeout_s=600)
        ... talk to eng.base_url ...

Presets: {kind: sglang | vllm | trtllm | dynamo | custom, health: /health, args: {flag: value},
command: [...] (custom, dynamo), ready_chat: false}. Experiment `engine_args` override preset args. The full
command is recorded in engine_cmd.txt. trtllm (TensorRT-LLM `trtllm-serve`, note 22): the model is
positional, flags keep their underscores, and the preset's `llm_api_options` (nested LLM-API settings: KV
cache dtype, block reuse, chunked prefill, …) are written to a YAML file passed as --extra_llm_api_options; an
`llm_api_options` dict in `engine_args` is deep-merged over it.
dynamo (NVIDIA Dynamo, docs/ops/plans/dynamo-a100.md): like custom, the preset's `command` (a launcher that
starts the frontend and the workers in this process group) formatted with {python} {port} {model_path}, then
the flags. `ready_chat: true`: ready = health 200 AND one 1-token chat answered (a frontend is up before its
workers are).
"""

from __future__ import annotations

import os
import random
import signal
import socket
import subprocess
import time
from collections.abc import Mapping
from pathlib import Path

import httpx
import yaml

ENTRY = {
    "sglang": ["-m", "sglang.launch_server", "--model-path"],
    "vllm": ["-m", "vllm.entrypoints.openai.api_server", "--model"],
    # `trtllm-serve` = tensorrt_llm.commands.serve:main (setup.py console_scripts), a DefaultGroup whose
    # `serve` command takes the model as its first argument; the module ends with `if __name__ == "__main__"`
    # (main branch, 2026-10; rc29 unverified → the record step checks `serve --help`)
    "trtllm": ["-m", "tensorrt_llm.commands.serve", "serve"],
}
OPTIONS_KEY = "llm_api_options"  # trtllm: nested settings → YAML file → --extra_llm_api_options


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


def _deep_merge(base: Mapping, over: Mapping) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, Mapping) and isinstance(out.get(k), Mapping) else v
    return out


def llm_api_options(preset: Mapping, overrides: Mapping | None = None) -> dict:
    """TensorRT-LLM LLM-API options of a trtllm preset: the preset's `llm_api_options`, with an
    `llm_api_options` dict from `engine_args` deep-merged over it (None values drop a key). Empty for other
    kinds."""
    if preset.get("kind") != "trtllm":
        return {}
    merged = _deep_merge(preset.get(OPTIONS_KEY) or {}, (overrides or {}).get(OPTIONS_KEY) or {})

    def drop_none(d: Mapping) -> dict:
        return {k: drop_none(v) if isinstance(v, Mapping) else v for k, v in d.items() if v is not None}

    return drop_none(merged)


def build_command(
    preset: Mapping,
    python: str,
    model_path: str,
    port: int,
    overrides: Mapping | None = None,
    options_path: str | Path = "trtllm-options.yaml",
) -> list[str]:
    """The engine's command line. trtllm: `options_path` is where Engine writes llm_api_options (if any)."""
    args = {**preset.get("args", {}), **(overrides or {})}
    if preset["kind"] in ("custom", "dynamo"):
        fill = {"port": port, "model_path": model_path, "python": python}
        return [part.format(**fill) for part in preset["command"]] + _flags(args)
    if preset["kind"] == "trtllm":
        args.pop(OPTIONS_KEY, None)
        extra = ["--extra_llm_api_options", str(options_path)] if llm_api_options(preset, overrides) else []
        return [
            python,
            *ENTRY["trtllm"],
            model_path,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            *_flags(args),
            *extra,
        ]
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
    # below 32700: Dynamo reads its worker ports (P + 1 .. P + 22) from a signed 16-bit setting
    # (DYN_SYSTEM_PORT), and the OS picks ephemeral ports above 32767 on Linux
    for _ in range(100):
        port = random.randint(20000, 32700)
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise EngineError("no free port below 32700")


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
        self.ready_chat = bool(preset.get("ready_chat", False))
        self.log_path = Path(log_path)
        # trtllm: the LLM-API options file sits next to the server log (recorded with the run)
        self.options = llm_api_options(preset, overrides)
        self.options_path = self.log_path.with_name(self.log_path.stem + ".trtllm-options.yaml")
        self.command = build_command(preset, python, model_path, self.port, overrides, self.options_path)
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
        if self.options:
            self.options_path.write_text(yaml.safe_dump(self.options, sort_keys=False))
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
                if httpx.get(self.base_url + self.health, timeout=2).status_code == 200 and (
                    not self.ready_chat or self._chat_ok()
                ):
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        raise EngineError(f"engine not ready after {timeout_s:.0f} s:\n{self._tail()}")

    def _chat_ok(self) -> bool:
        """One 1-token chat answered (ready_chat presets): the model is registered and a worker serves it."""
        body = {"model": "default", "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 1}
        return httpx.post(self.base_url + "/v1/chat/completions", json=body, timeout=30).status_code == 200

    def __exit__(self, *exc) -> None:
        if self.process and self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGTERM)  # whole process group: engines fork workers
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait()
        self._log.close()

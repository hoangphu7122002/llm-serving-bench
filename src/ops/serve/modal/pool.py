"""One GPU pool of the endpoint on Modal: SGLang on one L4 per replica, scaled by the scaler (not by Modal).

    LLMEP_POOL=llm-short modal deploy src/ops/serve/modal/pool.py      # app "llmep-llm-short", server "serve"
    LLMEP_POOL=llm-short modal run src/ops/serve/modal/pool.py::check  # one replica up, health, chat, to 0

The pool needs a Proxy Auth Token (`requires_proxy_auth`); `check` reads MODAL_PROXY_KEY and
MODAL_PROXY_SECRET from the environment (`set -a; . ./.env.modal; set +a`).
Without the token nobody but you can spend your GPU.

A Modal Server, not a Function: no request queue (the gateway has one; no container means 503).
`target_concurrency=0` turns Modal's own load-based scaling off, so the scaler alone sets the replica count
(`min_containers`, adapters/modal_scaler.py). `max_containers` is the hard ceiling that holds even if the
scaler misbehaves; `max_concurrency` = slots per replica is a second guard.
Weights come from the Volume `bench-models` (filled once by
src/ops/modal/app.py::setup), so a cold start loads from the Volume, not from HuggingFace.
Operator knobs have no defaults: a missing env var fails at deploy time.
"""

from __future__ import annotations

import os
import socket
import subprocess
import time
from pathlib import Path

import modal

POOL = os.environ["LLMEP_POOL"]  # llm-short | llm-long | ...
MODEL = os.environ.get("LLMEP_MODEL", "qwen3-4b")  # the name clients send (gateway route)
MODEL_DIR = os.environ.get("LLMEP_MODEL_DIR", "qwen3-4b-instruct-2507")  # folder inside the Volume
GPU = os.environ.get("LLMEP_GPU", "L4")
MAX_CONTAINERS = int(os.environ.get("LLMEP_MAX_CONTAINERS", "4"))  # hard ceiling, whatever the scaler asks
SLOTS = int(os.environ.get("LLMEP_SLOTS", "8"))  # = max_inflight_per_replica of the scaler pool
SCALEDOWN_S = int(os.environ.get("LLMEP_SCALEDOWN_S", "60"))
SNAPSHOT = os.environ.get("LLMEP_SNAPSHOT", "0") == "1"  # GPU memory snapshot (alpha)
PORT = 30000
CPU, MEMORY_MB = 4.0, 16384  # like the runner of the earlier sessions (src/ops/modal/app.py)
# only the laptop needs the file (it is baked into the image at deploy); in the container this
# module sits at /root/pool.py and has no repo around it
_HERE = Path(__file__).resolve()
REQUIREMENTS = (
    _HERE.parents[2] / "modal" / "sglang-requirements.txt"  # src/ops/modal/, next to src/ops/serve/
    if len(_HERE.parents) > 4
    else _HERE
)
PY = "/opt/sglang/bin/python"

image = (
    modal.Image.from_registry("nvidia/cuda:13.0.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install("git", "curl", "procps")
    .pip_install("uv")
    .add_local_file(REQUIREMENTS, "/tmp/sglang-requirements.txt", copy=True)
    .run_commands(
        "uv venv -q -p /usr/local/bin/python /opt/sglang",
        f"uv pip install -q -p {PY} --prerelease=allow -r /tmp/sglang-requirements.txt",
        f"uv pip uninstall -q -p {PY} sgl-deep-ep || true",
    )
    .env(
        {
            "HF_HOME": "/models/.hf",
            "PYTHONUNBUFFERED": "1",
            # the container imports this file again, so it needs the same knobs as the deploy
            "LLMEP_POOL": POOL,
            "LLMEP_MODEL": MODEL,
            "LLMEP_MODEL_DIR": MODEL_DIR,
            "LLMEP_GPU": GPU,
            "LLMEP_MAX_CONTAINERS": str(MAX_CONTAINERS),
            "LLMEP_SLOTS": str(SLOTS),
            "LLMEP_SCALEDOWN_S": str(SCALEDOWN_S),
            "LLMEP_SNAPSHOT": "1" if SNAPSHOT else "0",
            "TORCHINDUCTOR_COMPILE_THREADS": "1",  # parallel inductor compiles can break snapshot creation
        }
    )
)
models = modal.Volume.from_name("bench-models")
app = modal.App(f"llmep-{POOL}")


def _port_open() -> bool:
    with socket.socket() as sock:
        sock.settimeout(1)
        return sock.connect_ex(("127.0.0.1", PORT)) == 0


def server_cmd() -> list[str]:
    """The two backends of configs/engines/sglang-default.yaml (no nvcc/JIT); slots bound running requests."""
    return [
        PY, "-m", "sglang.launch_server",
        "--model-path", f"/models/{MODEL_DIR}", "--served-model-name", MODEL,
        "--host", "0.0.0.0", "--port", str(PORT),
        "--attention-backend", "triton", "--sampling-backend", "pytorch",
        "--max-running-requests", str(SLOTS),
        *(["--enable-memory-saver", "--enable-weights-cpu-backup"] if SNAPSHOT else []),
    ]  # fmt: skip


@app.server(
    name="serve",
    port=PORT,
    image=image,
    gpu=GPU,
    cpu=CPU,
    memory=MEMORY_MB,
    volumes={"/models": models},
    target_concurrency=0,  # 0 = Modal's load-based autoscaling off: the scaler decides
    max_concurrency=SLOTS,  # over this a container refuses the request
    min_containers=0,  # the scaler raises it
    max_containers=MAX_CONTAINERS,
    scaledown_window=SCALEDOWN_S,
    startup_timeout=15 * 60,  # SGLang can take more than 5 minutes to load (modal-examples #1553)
    enable_memory_snapshot=SNAPSHOT,
    experimental_options={"enable_gpu_snapshot": True} if SNAPSHOT else None,
)
class Serve:
    @modal.enter(snap=SNAPSHOT)  # with a snapshot this runs once, at snapshot time, not at every start
    def start(self):
        # the venv's bin dir holds ninja, which SGLang calls to JIT-compile its kernels
        env = {**os.environ, "PATH": f"{os.path.dirname(PY)}:{os.environ['PATH']}"}
        self.proc = subprocess.Popen(server_cmd(), env=env)  # noqa: S603 (fixed argv)
        while not _port_open():  # a dead engine must fail the container, not leave it idle
            if self.proc.poll() is not None:
                raise RuntimeError(f"sglang exited with code {self.proc.returncode}")
            time.sleep(2)
        if SNAPSHOT:
            warmup = {"model": MODEL, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16}
            for _ in range(3):  # warm up the kernels so the snapshot holds them
                self._post("/v1/chat/completions", warmup)
            self._post("/release_memory_occupation")  # GPU memory must be released to be snapshotted

    @modal.enter(snap=False)
    def wake(self):
        if SNAPSHOT:  # only after a restore; a plain start has nothing to resume
            self._post("/resume_memory_occupation")

    def _post(self, path: str, body: dict | None = None) -> None:
        import json
        import urllib.request

        headers = {"Content-Type": "application/json"}
        data = json.dumps(body or {}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data, headers)
        urllib.request.urlopen(req, timeout=120).read()


@app.local_entrypoint()
def check():
    """Needs a deployed pool. One replica up, wait for /health, one chat, then back to 0 replicas."""
    import json
    import urllib.error
    import urllib.request

    server = modal.Server.from_name(f"llmep-{POOL}", "serve")
    url = server.get_url()
    auth = {"Modal-Key": os.environ["MODAL_PROXY_KEY"], "Modal-Secret": os.environ["MODAL_PROXY_SECRET"]}
    server.update_autoscaler(min_containers=1)
    try:
        t0 = time.time()
        while True:
            try:
                urllib.request.urlopen(
                    urllib.request.Request(f"{url}/health", headers=auth), timeout=30
                ).read()
                break
            except (urllib.error.URLError, TimeoutError) as e:
                errors = server.stats().container_error_count
                if errors >= 3:  # a crash loop never turns healthy; stop paying for it
                    raise SystemExit(f"containers keep failing ({errors} errors): {e}") from e
                if time.time() - t0 > 15 * 60:
                    raise SystemExit(f"not healthy after 15 min: {e}") from e
                time.sleep(10)
        print(f"healthy after {time.time() - t0:.0f} s")
        body = json.dumps(
            {"model": MODEL, "messages": [{"role": "user", "content": "Say hi"}], "max_tokens": 8}
        )
        req = urllib.request.Request(
            f"{url}/v1/chat/completions", body.encode(), {"Content-Type": "application/json", **auth}
        )
        print(json.loads(urllib.request.urlopen(req, timeout=120).read())["choices"][0]["message"]["content"])
    finally:
        server.update_autoscaler(min_containers=0)

"""One GPU pool of the endpoint on Modal: SGLang on one L4 per replica, scaled by the scaler (not by Modal).

    LLMEP_POOL=llm-short modal deploy deploy/modal/pool.py     # app "llmep-llm-short", function "serve"
    modal run deploy/modal/pool.py::check                       # health + one chat, then stops (~1 GPU-min)

The pool needs a Proxy Auth Token (`requires_proxy_auth`); `check` reads MODAL_PROXY_KEY and
MODAL_PROXY_SECRET from the environment (`set -a; . ./.env.modal; set +a`).
Without the token nobody but you can spend your GPU.

The scaler writes `min_containers` (adapters/modal_scaler.py); `max_containers` here is the hard ceiling that
holds even if the scaler misbehaves. Weights come from the Volume `bench-models` (filled once by
scripts/vendors/modal/app.py::setup), so a cold start loads from the Volume, not from HuggingFace.
Operator knobs have no defaults: a missing env var fails at deploy time.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import modal

POOL = os.environ["LLMEP_POOL"]  # llm-short | llm-long | ...
MODEL = os.environ.get("LLMEP_MODEL", "qwen3-4b")  # the name clients send (gateway route)
MODEL_DIR = os.environ.get("LLMEP_MODEL_DIR", "qwen3-4b-instruct-2507")  # folder inside the Volume
GPU = os.environ.get("LLMEP_GPU", "L4")
MAX_CONTAINERS = int(os.environ.get("LLMEP_MAX_CONTAINERS", "4"))  # hard ceiling, whatever the scaler asks
SLOTS = int(os.environ.get("LLMEP_SLOTS", "32"))  # = max_inflight_per_replica of the scaler pool
SCALEDOWN_S = int(os.environ.get("LLMEP_SCALEDOWN_S", "60"))
PORT = 30000
REQUIREMENTS = (
    Path(__file__).resolve().parents[3] / "scripts" / "vendors" / "modal" / "sglang-requirements.txt"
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
    .env({"HF_HOME": "/models/.hf", "PYTHONUNBUFFERED": "1"})
)
models = modal.Volume.from_name("bench-models")
app = modal.App(f"llmep-{POOL}")


def server_cmd() -> list[str]:
    """The two backends of config/engines/sglang-default.yaml (no nvcc/JIT); slots bound running requests."""
    return [
        PY, "-m", "sglang.launch_server",
        "--model-path", f"/models/{MODEL_DIR}", "--served-model-name", MODEL,
        "--host", "0.0.0.0", "--port", str(PORT),
        "--attention-backend", "triton", "--sampling-backend", "pytorch",
        "--max-running-requests", str(SLOTS),
    ]  # fmt: skip


@app.function(
    image=image,
    gpu=GPU,
    volumes={"/models": models},
    min_containers=0,  # the scaler raises it
    max_containers=MAX_CONTAINERS,
    scaledown_window=SCALEDOWN_S,
    timeout=60 * 60,
)
@modal.concurrent(max_inputs=SLOTS)
@modal.web_server(PORT, startup_timeout=15 * 60, requires_proxy_auth=True)  # a Proxy Auth Token is required
def serve():
    subprocess.Popen(server_cmd())  # noqa: S603 (fixed argv)


@app.local_entrypoint()
def check():
    """Start one replica, wait for /health, send one chat, print the answer."""
    import json
    import urllib.request

    url = serve.get_web_url()
    auth = {"Modal-Key": os.environ["MODAL_PROXY_KEY"], "Modal-Secret": os.environ["MODAL_PROXY_SECRET"]}
    urllib.request.urlopen(urllib.request.Request(f"{url}/health", headers=auth), timeout=15 * 60).read()
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": "Say hi"}], "max_tokens": 8})
    req = urllib.request.Request(
        f"{url}/v1/chat/completions", body.encode(), {"Content-Type": "application/json", **auth}
    )
    print(json.loads(urllib.request.urlopen(req, timeout=120).read())["choices"][0]["message"]["content"])

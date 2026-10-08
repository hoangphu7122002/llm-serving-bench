"""GPU sessions on Modal: the same session3 scripts and CLIs as on the Lightning Studio, in a container.

    modal run scripts/vendors/modal/app.py::setup --models qwen3-4b,qwen3-4b-fp8        # CPU: models → Volume
    modal run scripts/vendors/modal/app.py::check     # L4 ~1 min: versions + flags
    modal run scripts/vendors/modal/app.py::bench --args "probe config/experiments/modal-parity.yaml"
    modal run scripts/vendors/modal/app.py::session --session-id 20261010-0900 [--gpu L4:2] [--hours 3]
    modal volume get bench-results session3/<id> results/session3/                       # results → laptop

Mapping from the Studio (docs/ops/runbook-gpu-session-modal.md):
    venv archive + stage_env.sh  → image: SGLang venv /opt/sglang (sglang-requirements.txt = Studio freeze)
                                   + bench venv /opt/bench (uv sync of pyproject.toml / uv.lock)
    ~/models                     → Volume "bench-models" at /models (MODEL_DIR)
    results/ on the Studio disk  → Volume "bench-results" at /results (committed every 5 min and at the end)
    git pull                     → the local checkout is mounted at /root/bench on every run (incl. .git)
    tmux + timeout + deadman     → function timeout: the container ends and billing stops, whatever happens
Cost (2026-10): L4 $0.80/h + CPU $0.047/core/h + RAM $0.008/GiB/h, per second; $30/month credit.
"""

from __future__ import annotations

import os
import subprocess
import threading
import time
from pathlib import Path

import modal

REPO = "/root/bench"  # cli.run ROOT = parents[2] of src/cli/run.py → /root/bench
HERE = Path(__file__).resolve().parent
# the image is defined from the laptop checkout; inside the container this file is /root/app.py
ROOT = HERE.parents[2] if modal.is_local() else Path(REPO)
SGLANG_PY = "/opt/sglang/bin/python"
BENCH_PY = "/opt/bench/bin/python"
CPU, MEMORY_MB = 4.0, 16384  # like the Studio's L4 machine (GCP g2-standard-4: 4 vCPU, 16 GB)

image = (
    # CUDA 13.0 devel (nvcc for FlashInfer JIT), like the Studio (/usr/local/cuda-13.0, driver 580)
    modal.Image.from_registry("nvidia/cuda:13.0.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install("git", "curl", "procps")
    .run_commands("git config --global --add safe.directory '*'")  # mounted checkout is owned by another uid
    .pip_install("uv", "pyyaml")  # pyyaml: setup_models reads config/models.yaml in the runtime python
    .add_local_file(HERE / "sglang-requirements.txt", "/tmp/sglang-requirements.txt", copy=True)
    .run_commands(
        "uv venv -q -p /usr/local/bin/python /opt/sglang",
        # --prerelease=allow: sglang 0.5.20 pins cuda-tile==1.6.0rc5; exact versions = the Studio venv
        f"uv pip install -q -p {SGLANG_PY} --prerelease=allow -r /tmp/sglang-requirements.txt",
        # MoE multi-node expert parallel; unused, and crashed server start on the Studio (setup_studio.sh)
        f"uv pip uninstall -q -p {SGLANG_PY} sgl-deep-ep || true",
    )
    .add_local_file(ROOT / "pyproject.toml", "/opt/bench-src/pyproject.toml", copy=True)
    .add_local_file(ROOT / "uv.lock", "/opt/bench-src/uv.lock", copy=True)
    .run_commands(
        "cd /opt/bench-src && UV_PROJECT_ENVIRONMENT=/opt/bench uv sync -q --frozen --no-default-groups"
        " --group data --group bench"
    )
    .env(
        {
            "ENGINE_PYTHON": SGLANG_PY,
            "PYTHON_CMD": BENCH_PY,
            "MODEL_DIR": "/models",
            "BENCH_PLATFORM": "modal",
            "HF_HOME": "/models/.hf",
            "PYTHONUNBUFFERED": "1",
        }
    )
    # mounted (not copied) on every run: edit locally, re-run, no rebuild. Big / private folders stay out;
    # data/corpus and the think-time table are the only data the benchmark reads.
    .add_local_dir(
        ROOT,
        REPO,
        ignore=[".venv", "**/__pycache__", "data", "results", ".claude", ".env", "**/.DS_Store", "models"],
    )
    .add_local_dir(ROOT / "data" / "corpus", f"{REPO}/data/corpus")
    .add_local_dir(ROOT / "results" / "traces", f"{REPO}/results/traces")
)

models_vol = modal.Volume.from_name("bench-models", create_if_missing=True)
results_vol = modal.Volume.from_name("bench-results", create_if_missing=True)
hf_secret = modal.Secret.from_name("hf")  # HF_TOKEN (modal secret create hf HF_TOKEN=…)
app = modal.App("llm-serving-bench", image=image)
VOLUMES = {"/models": models_vol, "/results": results_vol}


def _commit_every(seconds: int, stop: threading.Event) -> None:
    """Results survive a timeout or crash: commit the results Volume periodically."""
    while not stop.wait(seconds):
        results_vol.commit()


def _sh(cmd: str, env: dict[str, str] | None = None) -> int:
    print(f"[modal] $ {cmd}", flush=True)
    return subprocess.run(["bash", "-c", cmd], cwd=REPO, env={**os.environ, **(env or {})}).returncode


def _gpu_name(gpu: str) -> str:
    return gpu.split(":")[0]


@app.function(volumes=VOLUMES, secrets=[hf_secret], cpu=2.0, memory=4096, timeout=3600)
def setup_models(keys: list[str]) -> None:
    """Download the models (config/models.yaml keys) into the models Volume; idempotent. CPU only."""
    import yaml

    entries = yaml.safe_load(Path(f"{REPO}/config/models.yaml").read_text())
    for key in keys:
        hf_id = entries[key]["hf_id"]
        dest = Path("/models") / hf_id.split("/")[1].lower()
        if list(dest.glob("*.safetensors")):
            print(f"[setup] {key}: already at {dest}")
            continue
        print(f"[setup] {key}: downloading {hf_id} → {dest}", flush=True)
        t0 = time.time()
        subprocess.run(
            [
                "/opt/sglang/bin/hf", "download", hf_id,
                "--include", "*.safetensors", "--include", "*.json", "--include", "tokenizer*",
                "--local-dir", str(dest),
            ],
            check=True,
        )  # fmt: skip
        print(f"[setup] {key}: {time.time() - t0:.0f}s")
        models_vol.commit()
    _sh("du -sh /models/* 2>/dev/null")


def _run(cmd: str, env: dict[str, str]) -> int:
    stop = threading.Event()
    threading.Thread(target=_commit_every, args=(300, stop), daemon=True).start()
    try:
        return _sh(cmd, env)
    finally:
        stop.set()
        results_vol.commit()


@app.function(volumes=VOLUMES, secrets=[hf_secret], gpu="L4", cpu=CPU, memory=MEMORY_MB, timeout=24 * 3600)
def gpu_run(cmd: str, gpu: str, hours: float, env: dict[str, str]) -> int:
    """Run one shell command in the repo on the GPU; `timeout` ends it after `hours` (billing stops)."""
    env = {"BENCH_GPU": _gpu_name(gpu), **env}
    return _run(f"timeout --signal=INT {int(hours * 3600)} bash -c {_quote(cmd)}", env)


def _quote(s: str) -> str:
    return "'" + s.replace("'", "'\"'\"'") + "'"


def _remote(gpu: str):
    return gpu_run.with_options(gpu=gpu)


def _git_env() -> dict[str, str]:
    """The laptop checkout's commit, for the run files (a worktree .git can't resolve remotely)."""

    def git(*a: str) -> str:
        return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True).stdout.strip()

    dirty = git("status", "--porcelain", "--untracked-files=no")
    return {"BENCH_GIT_COMMIT": git("rev-parse", "HEAD"), "BENCH_GIT_DIRTY": "1" if dirty else "0"}


@app.local_entrypoint()
def setup(models: str = "qwen3-4b,qwen3-4b-fp8") -> None:
    setup_models.remote([m.strip() for m in models.split(",") if m.strip()])


@app.local_entrypoint()
def check(gpu: str = "L4") -> None:
    """Versions, GPU, models and the flags session3 uses — the Modal twin of 01_record.sh."""
    cmd = (
        "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader && "
        f'{SGLANG_PY} -c \'import sglang, torch, flashinfer; print("sglang", sglang.__version__, "torch",'
        ' torch.__version__, torch.version.cuda, "flashinfer", flashinfer.__version__)\' && '
        f"{BENCH_PY} -c 'import polars, httpx; print(\"bench venv ok\")' && "
        "ls /models && echo commit $BENCH_GIT_COMMIT dirty=$BENCH_GIT_DIRTY && "
        f"{SGLANG_PY} -m sglang.launch_server --help > /tmp/help.txt 2>&1; "
        "for f in attention-backend sampling-backend kv-cache-dtype mem-fraction-static "
        "chunked-prefill-size; do "
        'grep -q -- "--$f" /tmp/help.txt && echo "flag --$f ok" || echo "flag --$f MISSING"; done'
    )
    rc = _remote(gpu).remote(cmd, gpu, 0.25, _git_env())
    raise SystemExit(rc)


@app.local_entrypoint()
def bench(args: str, gpu: str = "L4", hours: float = 1.0, run_id: str = "") -> None:
    """One CLI (cli.<name> …) on the GPU; output under /results/<experiment name or 'bench'>/<run_id>.

    `--args "probe config/experiments/x.yaml"` → PYTHONPATH=src python -m cli.probe config/experiments/x.yaml
    --run-dir /results/runs/<run_id>."""
    name, *rest = args.split()
    run_id = run_id or time.strftime("%Y%m%d-%H%M%S")
    cmd = f"PYTHONPATH=src {BENCH_PY} -m cli.{name} {' '.join(rest)} --run-dir /results/runs/{run_id}"
    rc = _remote(gpu).remote(cmd, gpu, hours, _git_env())
    print(f"results: modal volume get bench-results runs/{run_id} results/modal/")
    raise SystemExit(rc)


@app.local_entrypoint()
def session(session_id: str, gpu: str = "L4", hours: float = 3.0, steps: str = "") -> None:
    """scripts/session3/run_all.sh (or `--steps 02_probe,03_winner`) into /results/session3/<session_id>."""
    env = {
        "SESSION_ID": session_id,
        "SESSION_DIR": f"/results/session3/{session_id}",
        "SESSION_LOG": f"/results/session3/{session_id}/session.log",
        "SESSION_DEADLINE": str(int(time.time() + hours * 3600)),
    }
    cmd = (
        "mkdir -p $SESSION_DIR && bash scripts/session3/run_all.sh"
        if not steps
        else " && ".join(f"bash scripts/session3/{s}.sh" for s in steps.split(","))
    )
    rc = _remote(gpu).remote(cmd, gpu, hours, {**_git_env(), **env})
    print(f"results: modal volume get bench-results session3/{session_id} results/session3/")
    raise SystemExit(rc)

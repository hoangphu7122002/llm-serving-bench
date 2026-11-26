"""GPU sessions on Modal: the same plan driver and CLIs as on the Lightning Studio, in a container.

Internals behind `python scripts/vendors/modal/cli.py <verb>` (README.md); direct use:
    modal run scripts/vendors/modal/app.py::setup --models qwen3-4b,qwen3-4b-fp8        # CPU: models → Volume
    modal run scripts/vendors/modal/app.py::check [--gpu L40S|L4:2] [--engine vllm|all]  # ~1 min
    modal run scripts/vendors/modal/app.py::bench --args "probe configs/experiments/modal-parity.yaml"
    modal run scripts/vendors/modal/app.py::session --plan quant-cache --session-no 4 \\
        --session-id 20261010-0900 [--gpu L4:2] [--hours 3]
    modal volume get bench-results runs/<name> results/runs/                       # results → laptop
    modal run scripts/vendors/modal/app.py::score --session runs/<name> [--reference base]  # CPU scoring

Mapping from the Studio (docs/ops/runbook-gpu-session-modal.md):
    venv archive + stage_env.sh  → image: SGLang venv /opt/sglang (sglang-requirements.txt = Studio freeze)
                                   + vLLM venv /opt/vllm (vllm-requirements.txt, vllm 0.30.0; plans with
                                     VALIDATE_ENGINE=vllm-… pick it via ENGINE_PYTHON_VLLM, see _lib.sh)
                                   + bench venv /opt/bench (uv sync of pyproject.toml / uv.lock)
    ~/models                     → Volume "bench-models" at /models (MODEL_DIR)
    results/ on the Studio disk  → Volume "bench-results" at /results (committed every 60 s and at the end)
    (new) JIT / compile caches   → Volume "bench-cache" at /cache: FlashInfer JIT, Triton, vLLM torch.compile
                                   (shortens the cold start from the 2nd run on)
    git pull                     → the local checkout is mounted at /root/bench on every run (incl. .git)
    tmux + timeout + deadman     → function timeout: the container ends and billing stops, whatever happens
Heavy outputs from session #4 on: HF runs repo (scripts/data/data_hub.py push-run / pull-run); `score` pulls a
session from there, scores it on CPU and pushes the reports back.
Cost (2026-10): L4 $0.80/h + CPU $0.047/core/h + RAM $0.008/GiB/h, per second; $30/month credit.
Several GPUs (`--gpu L4:2`, plans two-l4-*): CPU / RAM scale with the count (_remote), BENCH_GPU_COUNT is set;
the replica router (src/gateway, cli.route) runs in the bench venv (stdlib + httpx): no image change.
PD (two-l4-pd, note 17) needs mooncake-transfer-engine in the SGLang venv: end of sglang-requirements.txt;
NIXL (pd-debug-nixl, note 18): a late non-failing layer (NIXL_PINS).
vLLM PD (pd-debug-vllm / two-l4-pd-vllm, note 19): nixl (+ Mooncake) in the vLLM venv, end of
vllm-requirements.txt.
TensorRT-LLM (plan trtllm-l4-screen, note 22): a SEPARATE image from NGC
(nvcr.io/nvidia/tensorrt-llm/release:<TRTLLM_TAG>) with its own function gpu_run_trtllm, defined only when
BENCH_TRTLLM=1 (set by `cli.py … --image trtllm` / `check --engine trtllm`, and inside that image): other
`modal run`s never see, pull or build it, so a bad tag or a failed layer cannot break the other plans.
NVIDIA Dynamo (plan dynamo-a100, docs/ops/plans/dynamo-a100.md): the same pattern, image `dynamo` (pip venv
/opt/dynamo with ai-dynamo[vllm]) and function gpu_run_dynamo, defined only when BENCH_DYNAMO=1 (`cli.py …
--image dynamo` / `check --engine dynamo`); `check --engine dynamo --gpu A100-80GB:2` prints the NVLink
verdict.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
import uuid
from pathlib import Path

import modal

REPO = "/root/bench"  # cli.run ROOT = parents[2] of src/cli/run.py → /root/bench
HERE = Path(__file__).resolve().parent
# the image is defined from the laptop checkout; inside the container this file is /root/app.py
ROOT = HERE.parents[2] if modal.is_local() else Path(REPO)
SGLANG_PY = "/opt/sglang/bin/python"
VLLM_PY = "/opt/vllm/bin/python"
BENCH_PY = "/opt/bench/bin/python"
# one python per engine kind (configs/engines/*.yaml `kind`):
# scripts/ops/steps/_lib.sh engine_python <kind> reads
# ENGINE_PYTHON_<KIND>, so the same plan step picks the venv here as it stages one on the Studio
ENGINE_PYTHONS = {"sglang": SGLANG_PY, "vllm": VLLM_PY}
# PyPI 2026-09-30; the cu13 wheel bundles UCX (with its CUDA transports), libibverbs and libnuma
NIXL_PINS = "nixl==1.5.0 nixl-cu12==1.5.0 nixl-cu13==1.5.0"
# TensorRT-LLM (note 22): the NGC release image = TRT-LLM + its torch / CUDA / OpenMPI; python = the image's
# system one (Ubuntu 24.04, 3.12; the path is UNVERIFIED until `check --engine trtllm` prints it).
# 1.3.0rc29 = the tag the container docs name (2026-10-13).
TRTLLM_TAG = "1.3.0rc29"
TRTLLM_IMAGE = f"nvcr.io/nvidia/tensorrt-llm/release:{TRTLLM_TAG}"
TRTLLM_PY = "/usr/bin/python3"
TRTLLM_ON = os.environ.get("BENCH_TRTLLM") == "1"  # laptop: set by cli.py; container: set in the trtllm image
# NVIDIA Dynamo (plan dynamo-a100, docs/ops/plans/dynamo-a100.md): a pip venv /opt/dynamo with ai-dynamo[vllm]
# (v1.6.0 pins vllm 0.31.0 + nixl[cu13] 1.4.1, pyproject.toml at the tag) on the same CUDA 13 base as the main
# image; a separate image + function gpu_run_dynamo, defined only when BENCH_DYNAMO=1 (cli.py --image dynamo /
# check --engine dynamo). That the wheel set installs and imports on this base is UNVERIFIED until `check`.
DYNAMO_VERSION = "1.6.0"
DYNAMO_PY = "/opt/dynamo/bin/python"
DYNAMO_ON = os.environ.get("BENCH_DYNAMO") == "1"  # laptop: set by cli.py; container: set in the dynamo image
CACHE_DIR = "/cache"  # Volume "bench-cache": compile caches that survive between containers
CPU, MEMORY_MB = 4.0, 16384  # like the Studio's L4 machine (GCP g2-standard-4: 4 vCPU, 16 GB)

HEAVY_RUN_FILES = [
    "**/*.answers.parquet",
    "**/*.canary.jsonl",
    "**/*.server.log",
    "**/server.log",
    "**/levels/*.parquet",
    "**/gpu_U=*.parquet",
    "**/quality/raw",
    "**/quality/raw/**",
    "**/.dry-*",
    "**/*.router.jsonl",  # replica router request log (plans two-l4-*)
]

IMAGE_ENV = {
    # Mooncake wheel links libcudart.so.12 (image is CUDA 13): the pip runtime is in the SGLang venv;
    # the driver dirs stay
    "LD_LIBRARY_PATH": ":".join(
        [
            "/opt/sglang/lib/python3.12/site-packages/nvidia/cuda_runtime/lib",
            "/usr/local/nvidia/lib",
            "/usr/local/nvidia/lib64",
        ]
    ),
    "ENGINE_PYTHON": SGLANG_PY,  # default (steps that name no engine kind) = SGLang, as before
    **{f"ENGINE_PYTHON_{k.upper()}": py for k, py in ENGINE_PYTHONS.items()},
    "PYTHON_CMD": BENCH_PY,
    "MODEL_DIR": "/models",
    "BENCH_PLATFORM": "modal",
    "HF_HOME": "/models/.hf",
    "PYTHONUNBUFFERED": "1",
    # JIT / compile caches on the "bench-cache" Volume (FlashInfer keeps them under <base>/.cache/flashinfer)
    "FLASHINFER_WORKSPACE_BASE": f"{CACHE_DIR}/flashinfer",
    "TRITON_CACHE_DIR": f"{CACHE_DIR}/triton",
    "VLLM_CACHE_ROOT": f"{CACHE_DIR}/vllm",  # vLLM's torch.compile artefacts
}

# big / private folders stay out of the mounted checkout (both images mount the same repo)
REPO_IGNORE = [".venv", "**/__pycache__", "data", "results", ".claude", ".env", "**/.DS_Store", "models"]


def _with_repo(img):
    """Mounted (not copied) on every run: edit locally, re-run, no rebuild. data/corpus and the think-time
    table are the only data the benchmark reads."""
    return (
        img.add_local_dir(ROOT, REPO, ignore=REPO_IGNORE)
        .add_local_dir(ROOT / "data" / "corpus", f"{REPO}/data/corpus")
        .add_local_dir(ROOT / "results" / "traces", f"{REPO}/results/traces")
        # earlier runs' light files (capacity.json, configs/*.yaml, best.env): plans validate-* read them
        # (VALIDATE_FROM, REUSE_FROM). Heavy files are git-ignored locally too (.gitignore) and stay out.
        .add_local_dir(ROOT / "results" / "runs", f"{REPO}/results/runs", ignore=HEAVY_RUN_FILES)
    )


image = (
    # CUDA 13.0 devel (nvcc for FlashInfer JIT), like the Studio (/usr/local/cuda-13.0, driver 580)
    modal.Image.from_registry("nvidia/cuda:13.0.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install("git", "curl", "procps")
    .apt_install("libnuma1", "libibverbs1", "ibverbs-providers", "libcurl4")  # Mooncake (PD)
    .run_commands("git config --global --add safe.directory '*'")  # mounted checkout is owned by another uid
    .pip_install("uv", "pyyaml")  # pyyaml: setup_models reads configs/models.yaml in the runtime python
    .add_local_file(HERE / "sglang-requirements.txt", "/tmp/sglang-requirements.txt", copy=True)
    .run_commands(
        "uv venv -q -p /usr/local/bin/python /opt/sglang",
        # --prerelease=allow: sglang 0.5.20 pins cuda-tile==1.6.0rc5; exact versions = the Studio venv
        f"uv pip install -q -p {SGLANG_PY} --prerelease=allow -r /tmp/sglang-requirements.txt",
        # MoE multi-node expert parallel; unused, and crashed server start on the Studio (setup_studio.sh)
        f"uv pip uninstall -q -p {SGLANG_PY} sgl-deep-ep || true",
    )
    .add_local_file(HERE / "vllm-requirements.txt", "/tmp/vllm-requirements.txt", copy=True)
    .run_commands(
        # separate venv: vllm 0.30.0 and sglang 0.5.20 pin different dependency sets (both on torch 2.13.0)
        "uv venv -q -p /usr/local/bin/python /opt/vllm",
        f"uv pip install -q -p {VLLM_PY} --prerelease=allow -r /tmp/vllm-requirements.txt",
    )
    .add_local_file(ROOT / "pyproject.toml", "/opt/bench-src/pyproject.toml", copy=True)
    .add_local_file(ROOT / "uv.lock", "/opt/bench-src/uv.lock", copy=True)
    .run_commands(
        "cd /opt/bench-src && UV_PROJECT_ENVIRONMENT=/opt/bench uv sync -q --frozen --no-default-groups"
        " --group data --group bench"
    )
    # NIXL (plan pd-debug-nixl, note 18): the KV transfer backend sglang #23272 reported working where
    # Mooncake TCP failed. A LATE layer (only it rebuilds) that never fails the build: no matching wheel →
    # "nixl install FAILED" in the build log, `check` prints "nixl MISSING", the pd-debug-nixl variants are
    # skipped. --no-deps keeps the pinned SGLang set untouched (nixl-cu1x need only torch + numpy, already
    # there); nixl = a shim that picks nixl_cu13 from torch's CUDA version.
    .run_commands(f"uv pip install -q -p {SGLANG_PY} --no-deps {NIXL_PINS} || echo 'nixl install FAILED'")
    .env(IMAGE_ENV)
)
image = _with_repo(image)

# TensorRT-LLM image (note 22): NGC base (TRT-LLM's own torch / CUDA / MPI) + the bench venv; NOT the
# SGLang / vLLM venvs. No LD_LIBRARY_PATH override (the NGC image sets its own). Layers after the base never
# fail the build (`|| echo … FAILED`): `check --engine trtllm` then says what is missing.
TRTLLM_ENV = {
    "ENGINE_PYTHON": TRTLLM_PY,
    "ENGINE_PYTHON_TRTLLM": TRTLLM_PY,
    "PYTHON_CMD": BENCH_PY,
    "MODEL_DIR": "/models",
    "BENCH_PLATFORM": "modal",
    "BENCH_TRTLLM": "1",  # the container defines gpu_run_trtllm too (TRTLLM_ON)
    # OpenMPI (TRT-LLM spawns MPI workers even on 1 GPU): gVisor has no /sys/class/net, so UCX fails
    # (`UCX ERROR scandir(/sys/class/net)`, then MPI_ERR_OTHER at spawn). ob1 + vader/tcp spawns (note 22).
    "OMPI_MCA_pml": "ob1",
    "OMPI_MCA_btl": "self,vader,tcp",
    "HF_HOME": "/models/.hf",
    "PYTHONUNBUFFERED": "1",
    "TRITON_CACHE_DIR": f"{CACHE_DIR}/triton",
}


def trtllm_image():
    img = (
        modal.Image.from_registry(TRTLLM_IMAGE)
        .run_commands(
            "command -v git >/dev/null || (apt-get update -qq && apt-get install -y -qq git procps)"
            " || echo 'git install FAILED'",
            "git config --global --add safe.directory '*' || true",
            # uv as a standalone binary: nothing is pip-installed into the NGC system python
            "curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh"
            " || echo 'uv install FAILED'",
        )
        .add_local_file(ROOT / "pyproject.toml", "/opt/bench-src/pyproject.toml", copy=True)
        .add_local_file(ROOT / "uv.lock", "/opt/bench-src/uv.lock", copy=True)
        .run_commands(
            "cd /opt/bench-src && UV_PROJECT_ENVIRONMENT=/opt/bench uv sync -q --frozen --no-default-groups"
            " --group data --group bench || echo 'bench venv FAILED'"
        )
        .env(TRTLLM_ENV)
    )
    return _with_repo(img)


DYNAMO_ENV = {
    "ENGINE_PYTHON": DYNAMO_PY,
    "ENGINE_PYTHON_DYNAMO": DYNAMO_PY,  # _lib.sh engine_python dynamo (preset dynamo-vllm)
    "PYTHON_CMD": BENCH_PY,
    "MODEL_DIR": "/models",
    "BENCH_PLATFORM": "modal",
    "BENCH_DYNAMO": "1",  # the container defines gpu_run_dynamo too (DYNAMO_ON)
    "HF_HOME": "/models/.hf",
    "PYTHONUNBUFFERED": "1",
    "FLASHINFER_WORKSPACE_BASE": f"{CACHE_DIR}/flashinfer",
    "TRITON_CACHE_DIR": f"{CACHE_DIR}/triton",
    "VLLM_CACHE_ROOT": f"{CACHE_DIR}/vllm-dynamo",  # vLLM 0.31.0 compile artefacts, apart from 0.30.0's
}


def dynamo_image():
    img = (
        modal.Image.from_registry("nvidia/cuda:13.0.1-devel-ubuntu24.04", add_python="3.12")
        .apt_install("git", "curl", "procps")
        .apt_install("libnuma1", "libibverbs1", "ibverbs-providers")  # UCX / NIXL runtime libraries
        .run_commands("git config --global --add safe.directory '*'")
        .pip_install("uv")
        .run_commands(
            "uv venv -q -p /usr/local/bin/python /opt/dynamo",
            f"uv pip install -q -p {DYNAMO_PY} --prerelease=allow 'ai-dynamo[vllm]=={DYNAMO_VERSION}'"
            " || echo 'dynamo install FAILED'",
        )
        .add_local_file(ROOT / "pyproject.toml", "/opt/bench-src/pyproject.toml", copy=True)
        .add_local_file(ROOT / "uv.lock", "/opt/bench-src/uv.lock", copy=True)
        .run_commands(
            "cd /opt/bench-src && UV_PROJECT_ENVIRONMENT=/opt/bench uv sync -q --frozen --no-default-groups"
            " --group data --group bench"
        )
        .env(DYNAMO_ENV)
    )
    return _with_repo(img)


models_vol = modal.Volume.from_name("bench-models", create_if_missing=True)
results_vol = modal.Volume.from_name("bench-results", create_if_missing=True)
cache_vol = modal.Volume.from_name("bench-cache", create_if_missing=True)
hf_secret = modal.Secret.from_name("hf")  # HF_TOKEN (modal secret create hf HF_TOKEN=…)
app = modal.App("llm-serving-bench", image=image)
VOLUMES = {"/models": models_vol, "/results": results_vol}
GPU_VOLUMES = {**VOLUMES, CACHE_DIR: cache_vol}  # the cache is only written by GPU runs


COMMIT_EVERY_S = (
    60  # a preemption loses at most this much of the results Volume (was 300 s before 2026-10-14)
)
FINAL_GRACE_S = 300  # a restart with (almost) no time left still gets this long for report + push


def _commit_every(seconds: int, stop: threading.Event) -> None:
    """Results survive a timeout, crash or preemption: commit the results Volume periodically. A failed commit
    is printed (not silently ending the thread) and retried at the next tick."""
    while not stop.wait(seconds):
        for vol in (results_vol, cache_vol):
            try:
                vol.commit()
            except Exception as e:  # noqa: BLE001 — keep committing whatever went wrong once
                print(f"[modal] volume commit failed: {e!r}", flush=True)


def _attempt_s(hours: float, env: dict[str, str], now: float | None = None) -> int:
    """Hard stop (s) of THIS attempt. First start: the whole cap. A restart of the same launch after a
    preemption (resume.json on the Volume has this BENCH_LAUNCH_ID;
    scripts/ops/run_plan.sh writes it): only what
    is left of the cap since the first start, at least FINAL_GRACE_S (report + push), at most the cap."""
    cap = int(hours * 3600)
    if env.get("BENCH_RESUME") != "1" or not env.get("SESSION_DIR"):
        return cap
    try:
        st = json.loads((Path(env["SESSION_DIR"]) / "resume.json").read_text())
        if st.get("launch_id") != env.get("BENCH_LAUNCH_ID"):
            return cap
        left = float(st["first_start"]) + cap - (time.time() if now is None else now)
    except (OSError, ValueError, KeyError, TypeError):
        return cap
    return min(cap, max(int(left), FINAL_GRACE_S))


def _sh(cmd: str, env: dict[str, str] | None = None) -> int:
    print(f"[modal] $ {cmd}", flush=True)
    return subprocess.run(["bash", "-c", cmd], cwd=REPO, env={**os.environ, **(env or {})}).returncode


def _gpu_name(gpu: str) -> str:
    return gpu.split(":")[0]


def _gpu_count(gpu: str) -> int:
    """ "L4:2" → 2, "L4" → 1 (Modal's GPU string: kind[:count])."""
    _, _, n = gpu.partition(":")
    return int(n or 1)


@app.function(volumes=VOLUMES, secrets=[hf_secret], cpu=2.0, memory=4096, timeout=3600)
def setup_models(keys: list[str]) -> None:
    """Download the models (configs/models.yaml keys) into the models Volume; idempotent. CPU only."""
    import yaml

    entries = yaml.safe_load(Path(f"{REPO}/configs/models.yaml").read_text())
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
                "--include", "*.jinja", "--include", "*.txt",  # chat_template.jinja (transformers v5)
                "--local-dir", str(dest),
            ],
            check=True,
        )  # fmt: skip
        print(f"[setup] {key}: {time.time() - t0:.0f}s")
        models_vol.commit()
    _sh("du -sh /models/* 2>/dev/null")


def _run(cmd: str, env: dict[str, str]) -> int:
    stop = threading.Event()
    threading.Thread(target=_commit_every, args=(COMMIT_EVERY_S, stop), daemon=True).start()
    try:
        return _sh(cmd, env)
    finally:
        stop.set()
        results_vol.commit()
        cache_vol.commit()


@app.function(
    volumes=GPU_VOLUMES, secrets=[hf_secret], gpu="L4", cpu=CPU, memory=MEMORY_MB, timeout=24 * 3600
)
def gpu_run(cmd: str, gpu: str, hours: float, env: dict[str, str]) -> int:
    """Run one shell command in the repo on the GPU; `timeout` ends it after `hours` (billing stops). A
    session restarted after a preemption gets only what is left of `hours` (_attempt_s)."""
    env = {"BENCH_GPU": _gpu_name(gpu), "BENCH_GPU_COUNT": str(_gpu_count(gpu)), **env}
    limit = _attempt_s(hours, env)
    if limit < int(hours * 3600):
        print(
            f"[modal] RESUMED after preemption: hard stop in {limit / 60:.0f} min (cap {hours} h)", flush=True
        )
    return _run(f"timeout --signal=INT {limit} bash -c {_quote(cmd)}", env)


def _quote(s: str) -> str:
    return "'" + s.replace("'", "'\"'\"'") + "'"


if TRTLLM_ON:  # only BENCH_TRTLLM=1 (cli.py --image trtllm) defines it: other runs never build the NGC image

    @app.function(
        image=trtllm_image(),
        volumes=GPU_VOLUMES,
        secrets=[hf_secret],
        gpu="L4",
        cpu=CPU,
        memory=MEMORY_MB,
        timeout=24 * 3600,
    )
    def gpu_run_trtllm(cmd: str, gpu: str, hours: float, env: dict[str, str]) -> int:
        """gpu_run in the TensorRT-LLM image (note 22)."""
        env = {"BENCH_GPU": _gpu_name(gpu), "BENCH_GPU_COUNT": str(_gpu_count(gpu)), **env}
        return _run(f"timeout --signal=INT {_attempt_s(hours, env)} bash -c {_quote(cmd)}", env)


if DYNAMO_ON:  # only BENCH_DYNAMO=1 (cli.py --image dynamo) defines it: other runs never build that image

    @app.function(
        image=dynamo_image(),
        volumes=GPU_VOLUMES,
        secrets=[hf_secret],
        gpu="A100-80GB:2",
        cpu=CPU * 2,
        memory=MEMORY_MB * 2,
        timeout=24 * 3600,
    )
    def gpu_run_dynamo(cmd: str, gpu: str, hours: float, env: dict[str, str]) -> int:
        """gpu_run in the Dynamo image (plan dynamo-a100)."""
        env = {"BENCH_GPU": _gpu_name(gpu), "BENCH_GPU_COUNT": str(_gpu_count(gpu)), **env}
        return _run(f"timeout --signal=INT {_attempt_s(hours, env)} bash -c {_quote(cmd)}", env)


def _remote(gpu: str, image_name: str = "", memory_gb: float = 0.0):
    """gpu_run on `gpu`; CPU and RAM scale with the GPU count ("L4:2" → 8 cores, 32 GB): each replica runs
    its own engine processes (tokenizer, scheduler, detokenizer) next to the router and the load generator.
    image_name "trtllm": the TensorRT-LLM function (needs BENCH_TRTLLM=1, which cli.py sets).
    memory_gb > 0: the container's RAM in GiB instead of MEMORY_MB x GPUs (plans with a `memory_gb:` key, e.g.
    one-l4-hicache-64: a 64 GB host KV pool); 0 = the default, every other plan is unchanged."""
    n = _gpu_count(gpu)
    fn = gpu_run
    if image_name == "trtllm":
        if not TRTLLM_ON:
            raise SystemExit(
                "--image trtllm needs BENCH_TRTLLM=1 (python scripts/vendors/modal/cli.py sets it)"
            )
        fn = globals()["gpu_run_trtllm"]
    elif image_name == "dynamo":
        if not DYNAMO_ON:
            raise SystemExit(
                "--image dynamo needs BENCH_DYNAMO=1 (python scripts/vendors/modal/cli.py sets it)"
            )
        fn = globals()["gpu_run_dynamo"]
    elif image_name:
        raise SystemExit(f"--image {image_name}: '' (default) | trtllm | dynamo")
    memory_mb = int(memory_gb * 1024) if memory_gb > 0 else MEMORY_MB * n
    return fn.with_options(gpu=gpu, cpu=CPU * n, memory=memory_mb)


# the RAM the container sees: gVisor's /proc/meminfo and the cgroup limit (may differ from the request)
MEMINFO_CMD = (
    "echo '--- container memory ---'; grep -E 'MemTotal|MemAvailable' /proc/meminfo; "
    "for f in /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory/memory.limit_in_bytes; do "
    '[ -r "$f" ] && echo "$f $(cat $f)"; done; true'
)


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
def check(gpu: str = "L4", engine: str = "sglang", memory_gb: float = 0.0) -> None:
    """Versions, GPU, models and the flags the plans use — the Modal twin of the record step.

    --engine sglang (default, as before) | vllm | all: which engine venv(s) to report (and the vLLM flags);
    trtllm: the TensorRT-LLM image (note 22; BENCH_TRTLLM=1, set by cli.py) = the gate of plan
    trtllm-l4-screen.

    --memory-gb N: ask for N GiB of container RAM (plans with a `memory_gb:` key) and print what the container
    really sees (/proc/meminfo, cgroup limit) after the checks."""
    if engine not in ("sglang", "vllm", "all", "trtllm", "dynamo"):
        raise SystemExit(f"--engine {engine}: sglang | vllm | all | trtllm | dynamo")
    cmd = _check_cmd(engine)
    if memory_gb > 0:
        cmd += f"; {MEMINFO_CMD}"
    rc = _remote(gpu, engine if engine in ("trtllm", "dynamo") else "", memory_gb).remote(
        cmd, gpu, 0.25, _git_env()
    )
    raise SystemExit(rc)


@app.local_entrypoint()
def probe(
    cmd: str, gpu: str = "L4", minutes: float = 10, engine: str = "trtllm", memory_gb: float = 0.0
) -> None:
    """Run one shell command in the engine's container (a few minutes of GPU): quick environment checks,
    e.g. does MPI spawn work here (note 22). --engine trtllm needs BENCH_TRTLLM=1 (cli.py sets it);
    --engine "" = the default (SGLang / vLLM) image. --memory-gb N: N GiB of container RAM
    (docs/ops/plans/hicache-offload.md)."""
    rc = _remote(gpu, engine if engine in ("trtllm", "dynamo") else "", memory_gb).remote(
        cmd, gpu, minutes / 60, _git_env()
    )
    raise SystemExit(rc)


TRTLLM_FLAGS = (
    "max_num_tokens",
    "max_batch_size",
    "max_seq_len",
    "served_model_name",
    "extra_llm_api_options",
)


def _trtllm_check_cmd() -> str:
    """TensorRT-LLM image: GPU, python path + versions, the import (MPI / CUDA vs driver), /dev/shm (MPI under
    gVisor) and the trtllm-serve flags configs/engines/trtllm-default.yaml uses. Says MISSING instead of
    stopping."""
    py = (
        "import importlib.metadata as m, sys, torch; print('python', sys.executable, sys.version.split()[0]);"
        " print('tensorrt_llm', m.version('tensorrt_llm'), 'torch', torch.__version__, torch.version.cuda)"
    )
    imp = "import tensorrt_llm; print('trtllm import ok')"
    return (
        "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader && "
        f'{{ {TRTLLM_PY} -c "{py}" || echo "tensorrt_llm MISSING ({TRTLLM_PY})"; }} && '
        f'{{ {TRTLLM_PY} -c "{imp}" 2>&1 | tail -3; }} && '
        "{ df -h /dev/shm || true; } && "
        f"{{ {BENCH_PY} -c 'import polars, httpx; print(\"bench venv ok\")'"
        " || echo 'bench venv MISSING'; } && "
        "ls /models && echo commit $BENCH_GIT_COMMIT dirty=$BENCH_GIT_DIRTY && "
        f"{TRTLLM_PY} -m tensorrt_llm.commands.serve serve --help > /tmp/thelp.txt 2>&1; "
        f"for f in {' '.join(TRTLLM_FLAGS)}; do "
        'grep -q -- "--$f" /tmp/thelp.txt && echo "trtllm flag --$f ok"'
        ' || echo "trtllm flag --$f MISSING"; done'
    )


DYNAMO_FRONTEND_FLAGS = ("http-port", "router-mode", "discovery-backend")
DYNAMO_VLLM_FLAGS = (
    "disaggregation-mode",
    "kv-transfer-config",
    "kv-events-config",
    "served-model-name",
    "block-size",
    "max-num-batched-tokens",
)


def _dynamo_check_cmd() -> str:
    """Dynamo image (plan dynamo-a100): GPUs, the NVLink verdict between GPU0 and GPU1 (topo -m, nvlink -s,
    copy GB/s; scripts/ops/plan_steps.py topo = the plan's own gate), one NIXL / UCX WRITE GPU1 -> GPU0 (the
    start-up that failed under gVisor on L4, note 19), versions, imports and the launcher's flags. Says
    MISSING instead of stopping."""
    py = (
        "import importlib.metadata as m; print(*[f'{p} {m.version(p)}' for p in"
        " ('ai-dynamo', 'vllm', 'nixl', 'torch')])"
    )
    probe = "/tmp/link-probe.txt"
    return (
        "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; "
        "nvidia-smi topo -m 2>&1 | tee /tmp/topo.txt; nvidia-smi nvlink -s 2>&1 | tee /tmp/nvlink.txt; "
        f"timeout 300 {DYNAMO_PY} scripts/vendors/dynamo/link_probe.py --nixl 2>&1 | tee {probe}; "
        f"PYTHONPATH=src {BENCH_PY} scripts/ops/plan_steps.py topo"
        " --topo /tmp/topo.txt --nvlink /tmp/nvlink.txt"
        f" --probe {probe} --out /tmp/topo.json | sed 's/^/NVLINK VERDICT /'; "
        f'{{ {DYNAMO_PY} -c "{py}" || echo "dynamo venv MISSING ({DYNAMO_PY})"; }}; '
        f"{{ {DYNAMO_PY} -c 'import dynamo.vllm, dynamo.frontend; print(\"dynamo import ok\")'"
        " 2>&1 | tail -3; }; "
        f"{{ {BENCH_PY} -c 'import polars, httpx; print(\"bench venv ok\")'"
        " || echo 'bench venv MISSING'; }; "
        "ls /models; echo commit $BENCH_GIT_COMMIT dirty=$BENCH_GIT_DIRTY; "
        f"{DYNAMO_PY} -m dynamo.frontend --help > /tmp/fhelp.txt 2>&1; "
        f"{DYNAMO_PY} -m dynamo.vllm --help > /tmp/whelp.txt 2>&1; "
        f"for f in {' '.join(DYNAMO_FRONTEND_FLAGS)}; do "
        'grep -q -- "--$f" /tmp/fhelp.txt && echo "frontend flag --$f ok"'
        ' || echo "frontend flag --$f MISSING"; done; '
        f"for f in {' '.join(DYNAMO_VLLM_FLAGS)}; do "
        'grep -q -- "--$f" /tmp/whelp.txt && echo "worker flag --$f ok"'
        ' || echo "worker flag --$f MISSING"; done'
    )


def _check_cmd(engine: str) -> str:
    if engine == "trtllm":
        return _trtllm_check_cmd()
    if engine == "dynamo":
        return _dynamo_check_cmd()
    sglang_cmd = (
        "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader && "
        "{ nvidia-smi topo -m || true; } && "  # several GPUs: PCIe / NVLink between them (tensor parallel)
        f'{SGLANG_PY} -c \'import sglang, torch, flashinfer; print("sglang", sglang.__version__, "torch",'
        ' torch.__version__, torch.version.cuda, "flashinfer", flashinfer.__version__)\' && '
        f"{BENCH_PY} -c 'import polars, httpx; print(\"bench venv ok\")' && "
        # PD disaggregation (plan two-l4-pd, note 17): the KV transfer engine imports, and sglang finds it
        f"{{ {SGLANG_PY} -c 'from mooncake.engine import TransferEngine; print(\"mooncake ok\")'"
        ' || echo "mooncake MISSING (plan two-l4-pd will fail)"; } && '
        # NIXL backend (plan pd-debug-nixl, note 18): imports next to torch (the shim picks nixl_cu13)
        f"{{ {SGLANG_PY} -c 'import torch; from nixl._api import nixl_agent; print(\"nixl ok\")'"
        ' || echo "nixl MISSING (plan pd-debug-nixl will skip its variants)"; } && '
        "ls /models && echo commit $BENCH_GIT_COMMIT dirty=$BENCH_GIT_DIRTY && "
        f"{SGLANG_PY} -m sglang.launch_server --help > /tmp/help.txt 2>&1; "
        "for f in attention-backend sampling-backend kv-cache-dtype mem-fraction-static "
        "chunked-prefill-size disaggregation-mode disaggregation-transfer-backend "
        # HiCache (plan one-l4-hicache-64, note 20 §5): host KV pool flags + the cache report (prefix_hit)
        "enable-hierarchical-cache hicache-size hicache-write-policy enable-cache-report; do "
        'grep -q -- "--$f" /tmp/help.txt && echo "flag --$f ok" || echo "flag --$f MISSING"; done'
    )
    if engine == "sglang":
        return sglang_cmd
    vllm_py = (
        "import importlib.metadata as m, torch; print('vllm', m.version('vllm'), 'torch', torch.__version__,"
        " torch.version.cuda, 'flashinfer', m.version('flashinfer-python'))"
    )
    vllm_cmd = (
        f'{VLLM_PY} -c "{vllm_py}" && '
        # vLLM PD (plans pd-debug-vllm / two-l4-pd-vllm, note 19): NIXL imports the way vLLM loads it
        f"{{ {VLLM_PY} -c 'import torch; from nixl._api import nixl_agent; print(\"vllm nixl ok\")'"
        ' || echo "vllm nixl MISSING (plans pd-debug-vllm / two-l4-pd-vllm will fail)"; } && '
        f"{{ {VLLM_PY} -c 'from mooncake.engine import TransferEngine; print(\"vllm mooncake ok\")'"
        ' || echo "vllm mooncake MISSING (variant mooncake-tcp of pd-debug-vllm will fail)"; } && '
        f"{VLLM_PY} -m vllm.entrypoints.openai.api_server --help > /tmp/vhelp.txt 2>&1; "
        "for f in linear-backend kv-cache-dtype gpu-memory-utilization max-num-batched-tokens "
        "kv-transfer-config enforce-eager; do "
        'grep -q -- "--$f" /tmp/vhelp.txt && echo "vllm flag --$f ok" || echo "vllm flag --$f MISSING"; done'
    )
    return vllm_cmd if engine == "vllm" else f"{sglang_cmd}; {vllm_cmd}"


@app.local_entrypoint()
def bench(args: str, gpu: str = "L4", hours: float = 1.0, run_id: str = "") -> None:
    """One CLI (cli.<name> …) on the GPU; output under /results/<experiment name or 'bench'>/<run_id>.

    `--args "probe configs/experiments/x.yaml"`
    → PYTHONPATH=src python -m cli.probe configs/experiments/x.yaml
    --run-dir /results/runs/<run_id>."""
    name, *rest = args.split()
    run_id = run_id or time.strftime("%Y%m%d-%H%M%S")
    cmd = f"PYTHONPATH=src {BENCH_PY} -m cli.{name} {' '.join(rest)} --run-dir /results/runs/{run_id}"
    rc = _remote(gpu).remote(cmd, gpu, hours, _git_env())
    print(f"results: modal volume get bench-results runs/{run_id} results/modal/")
    raise SystemExit(rc)


@app.local_entrypoint()
def session(
    plan: str,
    session_no: str,
    session_id: str,
    gpu: str = "L4",
    hours: float = 3.0,
    driver: str = "",
    env_json: str = "",
    image: str = "",
    memory_gb: float = 0.0,
) -> None:
    """`bash scripts/ops/run_plan.sh <plan>` (same driver as on the Studio) into /results/runs/<run name>.

    --env-json '{"VALIDATE_USERS": "300,450"}': plan params for this run (env beats the plan's default).
    --image trtllm: in the TensorRT-LLM image (plan trtllm-l4-screen, note 22; needs BENCH_TRTLLM=1).
    --memory-gb N: container RAM in GiB (cli.py passes the plan's `memory_gb:` key; 0 = the default)."""
    name = f"{session_id}_session{session_no}_{plan}"
    env = _session_env(name, session_id, session_no, hours, uuid.uuid4().hex)
    cmd = f"mkdir -p $SESSION_DIR && bash {driver or 'scripts/ops/run_plan.sh'} {_quote(plan)}"
    # spawn, not a blocking call: that call is owned by this process, so when the laptop sleeps (lid closed)
    # Modal cancels the running input ~2 min later ("Received a cancellation signal", 24a, 25c);
    # a spawned call lives on Modal.
    call = _remote(gpu, image, memory_gb).spawn(
        cmd, gpu, hours, {**_git_env(), **json.loads(env_json or "{}"), **env}
    )
    print(f"spawned {call.object_id}: the run no longer needs this laptop; progress: modal app logs <app id>")
    print(f"results: modal volume get bench-results runs/{name} results/runs/")


def _session_env(name: str, session_id: str, session_no: str, hours: float, launch_id: str) -> dict[str, str]:
    """The session's env. Modal re-invokes a preempted input with the SAME arguments, so `launch_id` (made
    once on the laptop) tells run_plan.sh a restart of this launch from a new launch with the same --id
    (BENCH_RESUME=1: scripts/ops/run_plan.sh resumes, the cap counts from the first start;
    docs/ops runbook)."""
    d = f"/results/runs/{name}"
    return {
        "SESSION_ID": session_id,
        "SESSION_NO": session_no,
        "SESSION_DIR": d,
        "SESSION_LOG": f"{d}/session.log",
        # fallback only: run_plan.sh replaces it with first container start + hours (resume.json)
        "SESSION_DEADLINE": str(int(time.time() + hours * 3600)),
        "BENCH_RESUME": "1",
        "BENCH_LAUNCH_ID": launch_id,
        "BENCH_HOURS": str(hours),
    }


RUNS_DIR = "/tmp/runs"  # sessions pulled from the HF runs repo (container disk, gone when it ends)
SCORE_INPUTS = ("*metadata.json", "*.answers.parquet", "*.canary.jsonl", "quality/raw/*")


@app.function(secrets=[hf_secret], cpu=2.0, memory=4096, timeout=3600)
def score_session(session: str, reference: str, quality_reference: str) -> str:
    """CPU only: pull the session's answers / canary / quality raw files from the HF runs repo, write
    report/quality.md (quality pack) and report/answers.md (load-test answers), push them back."""
    hub = f"{BENCH_PY} scripts/data/data_hub.py"
    local = f"{RUNS_DIR}/{session}"
    include = " ".join(f"'{g}'" for g in SCORE_INPUTS)
    if _sh(f"{hub} pull-run --session {session} --dest {RUNS_DIR} --include {include}"):
        raise SystemExit(f"pull of {session} failed")
    cli = f"PYTHONPATH=src {BENCH_PY} -m cli"
    reports = []
    if Path(f"{local}/quality/raw").is_dir():
        _sh(
            f"{cli}.quality score --raw-dir {local}/quality/raw --reference {quality_reference}"
            f" --out {local}/report/quality.md"
        )
        reports.append(f"{local}/report/quality.md")
    ref = f" --reference {_quote(reference)}" if reference else ""
    _sh(f"{cli}.answers {local}{ref} --out {local}/report/answers.md")
    reports.append(f"{local}/report/answers.md")
    if _sh(f"{hub} push-run --session {local}"):  # unchanged inputs are skipped by the Hub
        raise SystemExit(f"push of {session} reports failed")
    return "\n\n".join(Path(r).read_text() for r in reports if Path(r).exists())


@app.local_entrypoint()
def score(session: str, reference: str = "", quality_reference: str = "bf16") -> None:
    """`--session runs/<name>`: score a pushed session on CPU; reports go to the HF runs repo (report/)."""
    print(score_session.remote(session, reference, quality_reference))
    hub = "uv run python scripts/data/data_hub.py"
    print(f"reports: {hub} pull-run --session {session} --include 'report/*'")

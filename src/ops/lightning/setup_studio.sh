#!/usr/bin/env bash
# Set up the Lightning Studio for serving experiments. Idempotent: safe to re-run after a restart.
#
# Runs on the Studio (free CPU-4 is enough — nothing here needs a GPU):
#   bash src/ops/lightning/setup_studio.sh            # venv + SGLang + study models
#   MODELS="Qwen/Qwen2.5-7B-Instruct" bash src/ops/lightning/setup_studio.sh   # add a model later (ask first: > 5 GB)
#   MODELS="RedHatAI/Qwen3-4B-Instruct-2507-quantized.w4a16" bash src/ops/lightning/setup_studio.sh
#                                    # GPU session 4: INT4 weights only (3.4 GB) → ~/models/qwen3-4b-instruct-2507-quantized.w4a16
#   SLIM=1 bash src/ops/lightning/setup_studio.sh     # also delete ~/venvs/sglang after packing (archive is enough)
#   ENGINE=vllm SLIM=1 bash src/ops/lightning/setup_studio.sh
#                                    # GPU session 7a: the vLLM venv instead (VLLM_VERSION, default 0.30.0; own archive;
#                                    # models: only the FP8 one unless MODELS is set). The SGLang venv is not touched.
#   ENGINE=trtllm SLIM=1 bash src/ops/lightning/setup_studio.sh
#                                    # TensorRT-LLM trial (note 22, plan trtllm-l4-screen): own venv + archive, pip wheel
#                                    # (TRTLLM_VERSION, default 1.3.0rc29; torch 2.10.0 cu130 first; needs libopenmpi-dev,
#                                    # installed with sudo apt if missing). NON-failing for the others: a failed install
#                                    # prints "trtllm install FAILED" and exits 3 before packing; sglang / vllm untouched.
#   NO_ARCHIVE=1 NO_SUDO=1 …          # shared lab box (src/ops/box/cli.py): no venv archive (disk), never sudo apt
#                                    # (a missing libmpi stops the trtllm install with exit 3 and says so;
#                                    #  MPI_SYSROOT=<dir with usr/lib/x86_64-linux-gnu/libmpi.so*> is used instead)
#
# Outputs:
#   ~/venvs/<engine>   engine runtime venv, engine = sglang (default) | vllm | trtllm (separate from the repo's laptop-side .venv)
#   ~/models/<name>    model weights (safetensors + json + tokenizer only; never committed)
#   ~/cache/<engine>-venv.tar.zst   the venv as one archive (stage_env.sh; also restores a deleted venv)
#
# Storage is billed per GB per day even while the Studio is stopped (2026-10-08: ~65 GB → 0.18 credits/day),
# so the uv download cache is cleaned at the end and unused models should be deleted.
set -euo pipefail

ENGINE="${ENGINE:-sglang}"                   # sglang | vllm | trtllm: which engine's venv this run builds
case "$ENGINE" in sglang | vllm | trtllm) ;; *) echo "unknown ENGINE=$ENGINE (sglang | vllm | trtllm)"; exit 2 ;; esac
SGLANG_VERSION="${SGLANG_VERSION:-0.5.20}"   # pinned; change deliberately (see CLAUDE.md "ask before")
VLLM_VERSION="${VLLM_VERSION:-0.30.0}"       # pinned (user-approved 2026-10-10): needs torch==2.13.0, flashinfer-python==0.6.18.post1
# TensorRT-LLM (note 22): 1.3.0rc29 = the release the install + NGC container docs name (2026-09-29); its install docs
# pin torch 2.10.0 (cu130) + CUDA 13.1, Python 3.12. Trial only, NOT an approved project pin (ask before changing).
TRTLLM_VERSION="${TRTLLM_VERSION:-1.3.0rc29}"
TRTLLM_TORCH="${TRTLLM_TORCH:-2.10.0}"
VENV="${VENV:-$HOME/venvs/$ENGINE}"
MODEL_DIR="${MODEL_DIR:-$HOME/models}"
# repo or repo=dir (dir under $MODEL_DIR; default: lowercase repo basename)
if [ "$ENGINE" = vllm ]; then DEFAULT_MODELS="Qwen/Qwen3-4B-Instruct-2507-FP8"   # the one model session 7a serves
elif [ "$ENGINE" = trtllm ]; then DEFAULT_MODELS="Qwen/Qwen3-4B-Instruct-2507-FP8 Qwen/Qwen3-4B-Instruct-2507"  # FP8, bf16 fallback (note 22)
else DEFAULT_MODELS="Qwen/Qwen3-0.6B Qwen/Qwen3-4B-Instruct-2507 Qwen/Qwen3-4B-Instruct-2507-FP8 RedHatAI/Qwen3-4B-Instruct-2507-quantized.w4a16 andyjjrt/Qwen3-4B-Instruct-2507-Eagle3=eagle3-qwen3-4b-2507"; fi
MODELS="${MODELS:-$DEFAULT_MODELS}"
ARCHIVE="$HOME/cache/$ENGINE-venv.tar.zst"

log() { printf '\n[setup] %s\n' "$*"; }

# uv-managed CPython (not /usr/bin/python3.12): the system Python lacks dev headers (Python.h), and Triton
# JIT-compiles a small C module against them at server start. Recreate the venv if it uses another python.
# Keep that interpreter on the persistent disk ($HOME = /teamspace/studios/this_studio), not /home/zeus.
export UV_PYTHON_INSTALL_DIR="$HOME/.uv/python"
# Copy instead of hardlink: linking from uv's cache onto the Studio filesystem fails ("No such file").
export UV_LINK_MODE=copy
log "venv: $VENV (uv-managed python 3.12 in $UV_PYTHON_INSTALL_DIR)"
if [ -x "$VENV/bin/python" ] && [[ "$(readlink -f "$VENV/bin/python")" != "$UV_PYTHON_INSTALL_DIR"/* ]]; then
  log "venv python is outside $UV_PYTHON_INSTALL_DIR — recreating"; rm -rf "$VENV"
fi
# fast path: the venv was deleted to save storage but the archive is there → unpack it (~1 min, not ~15)
if [ ! -x "$VENV/bin/python" ] && [ -f "$ARCHIVE" ]; then
  log "restoring venv from $ARCHIVE"
  mkdir -p "$(dirname "$VENV")"
  zstd -q -d -T0 -c "$ARCHIVE" | tar -C "$(dirname "$VENV")" -xf -
fi
[ -x "$VENV/bin/python" ] || uv venv -q --clear --managed-python -p 3.12 "$VENV"

if [ "$ENGINE" = sglang ]; then
  if "$VENV/bin/python" -c "import sglang, sys; sys.exit(sglang.__version__ != '$SGLANG_VERSION')" 2>/dev/null; then
    log "sglang $SGLANG_VERSION already installed"
  else
    log "installing sglang==$SGLANG_VERSION (large: torch + CUDA wheels)"
    # --prerelease=allow: sglang 0.5.20 pins cuda-tile==1.6.0rc5 (sdist-only pre-release)
    uv pip install -q -p "$VENV" --prerelease=allow "sglang==$SGLANG_VERSION" "huggingface_hub[cli]"
  fi

  # sgl-deep-ep (MoE expert-parallel, multi-node) is unused here and crashes server start on the Studio:
  # its NCCL self-check parses "/proc/self/maps" and gets "(deleted)" for libnccl on the Studio filesystem.
  # SGLang wraps the import in `except ImportError`, so removing it is safe for dense single-GPU models.
  uv pip uninstall -q -p "$VENV" sgl-deep-ep 2>/dev/null || true
elif [ "$ENGINE" = trtllm ]; then
  # LATE, NON-failing stage (like the Modal nixl layer): only this ENGINE's run can fail, and it says so.
  if "$VENV/bin/python" -c "import importlib.metadata as m, sys; sys.exit(m.version('tensorrt_llm') != '$TRTLLM_VERSION')" 2>/dev/null; then
    log "tensorrt_llm $TRTLLM_VERSION already installed"
  else
    # the wheel links OpenMPI even on one GPU (install docs: apt libopenmpi-dev)
    MPI_LIB="${MPI_SYSROOT:-/nonexistent}/usr/lib/x86_64-linux-gnu"
    if ls "$MPI_LIB"/libmpi.so* >/dev/null 2>&1; then
      log "OpenMPI from MPI_SYSROOT ($MPI_LIB)"
      export LD_LIBRARY_PATH="$MPI_LIB:${LD_LIBRARY_PATH:-}" OPAL_PREFIX="$MPI_SYSROOT/usr"
    elif ! ldconfig -p 2>/dev/null | grep -q libmpi.so && [ "${NO_SUDO:-0}" = 1 ]; then
      log "trtllm install FAILED: libmpi missing and NO_SUDO=1 (ask the box owner to apt install libopenmpi-dev)"
      exit 3
    elif ! ldconfig -p 2>/dev/null | grep -q libmpi.so; then
      log "installing libopenmpi-dev (sudo apt)"
      { sudo apt-get update -qq && sudo apt-get install -y -qq libopenmpi-dev; } || log "libopenmpi-dev install failed"
    fi
    log "installing torch==$TRTLLM_TORCH (cu130), then tensorrt_llm==$TRTLLM_VERSION (large; ~15 min)"
    # torch first from the cu130 index, then pinned as a constraint: pip would swap it for a cu128 build (install docs)
    echo "torch==$TRTLLM_TORCH" >"$VENV/torch-constraint.txt"
    if ! { uv pip install -q -p "$VENV" "torch==$TRTLLM_TORCH" --index-url https://download.pytorch.org/whl/cu130 &&
      uv pip install -q -p "$VENV" --prerelease=allow -c "$VENV/torch-constraint.txt" \
        "tensorrt_llm==$TRTLLM_VERSION" "huggingface_hub[cli]"; }; then
      log "trtllm install FAILED (other engines' venvs untouched; note 22 risks)"
      exit 3
    fi
  fi
else
  # version from the package metadata: `import vllm` needs no GPU but takes long and may warn on the CPU Studio
  if "$VENV/bin/python" -c "import importlib.metadata as m, sys; sys.exit(m.version('vllm') != '$VLLM_VERSION')" 2>/dev/null; then
    log "vllm $VLLM_VERSION already installed"
  else
    log "installing vllm==$VLLM_VERSION (large: torch + CUDA wheels; ~10 min)"
    # vllm 0.30.0 pins torch==2.13.0 (the SGLang venv's torch) and flashinfer-python==0.6.18.post1 itself
    uv pip install -q -p "$VENV" "vllm==$VLLM_VERSION" "huggingface_hub[cli]"
  fi
fi

mkdir -p "$MODEL_DIR"
for entry in $MODELS; do
  model="${entry%%=*}"
  if [[ "$entry" == *=* ]]; then dest="$MODEL_DIR/${entry#*=}"
  else dest="$MODEL_DIR/$(basename "$model" | tr '[:upper:]' '[:lower:]')"; fi
  if ls "$dest"/*.safetensors >/dev/null 2>&1; then
    log "model $model already at $dest"
  else
    log "downloading $model -> $dest"
    # repeat --include per pattern: extra bare args are parsed as FILENAMES and disable --include
    "$VENV/bin/hf" download "$model" --include "*.safetensors" --include "*.json" --include "tokenizer*" --include "*.jinja" --include "*.txt" \
      --local-dir "$dest"
  fi
done

# Pack the venv into one archive. On a freshly switched GPU machine, reading ~70k small files from the synced
# Studio disk takes minutes (lazy fetch); one sequential archive → local disk is much faster (src/ops/lightning/stage_env.sh).
if [ "${NO_ARCHIVE:-0}" = 1 ]; then
  log "NO_ARCHIVE=1: venv not packed"
else
mkdir -p "$(dirname "$ARCHIVE")"
if [ ! -f "$ARCHIVE" ] || [ -n "$(find "$VENV" -newer "$ARCHIVE" -print -quit)" ]; then
  log "packing venv -> $ARCHIVE"
  tar -C "$(dirname "$VENV")" -cf - "$(basename "$VENV")" | zstd -q -T0 -3 -f -o "$ARCHIVE.tmp"
  mv "$ARCHIVE.tmp" "$ARCHIVE"
else
  log "archive up to date: $ARCHIVE"
fi
ls -lh "$ARCHIVE"
fi

log "done. versions:"
if [ "$ENGINE" = trtllm ]; then  # metadata only: `import tensorrt_llm` wants the GPU and the MPI libs
  "$VENV/bin/python" -c "import importlib.metadata as m; print('tensorrt_llm', m.version('tensorrt_llm'), '| torch', m.version('torch'))"
elif [ "$ENGINE" = sglang ]; then
  "$VENV/bin/python" -c "import sglang, torch; print('sglang', sglang.__version__, '| torch', torch.__version__, '| cuda build', torch.version.cuda)"
else
  "$VENV/bin/python" -c "import importlib.metadata as m, torch; print('vllm', m.version('vllm'), '| flashinfer-python', m.version('flashinfer-python'), '| torch', torch.__version__, '| cuda build', torch.version.cuda)"
fi

uv cache clean -q 2>/dev/null || true   # ~9 GB of downloaded wheels, billed as storage, never needed again
if [ "${SLIM:-0}" = 1 ]; then log "SLIM=1: removing $VENV (restored from the archive next time)"; rm -rf "$VENV"; fi
du -sh "$MODEL_DIR"/* "$HOME/cache" "$(dirname "$VENV")" 2>/dev/null

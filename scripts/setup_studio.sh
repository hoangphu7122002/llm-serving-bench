#!/usr/bin/env bash
# Set up the Lightning Studio for serving experiments. Idempotent: safe to re-run after a restart.
#
# Runs on the Studio (free CPU-4 is enough — nothing here needs a GPU):
#   bash scripts/setup_studio.sh            # venv + SGLang + dev models
#   MODELS="Qwen/Qwen2.5-7B-Instruct" bash scripts/setup_studio.sh   # add a model later (ask first: > 5 GB)
#
# Outputs:
#   ~/venvs/sglang     SGLang runtime venv (separate from the repo's laptop-side .venv)
#   ~/models/<name>    model weights (safetensors + json + tokenizer only; never committed)
set -euo pipefail

SGLANG_VERSION="${SGLANG_VERSION:-0.5.20}"   # pinned; change deliberately (see CLAUDE.md "ask before")
VENV="${VENV:-$HOME/venvs/sglang}"
MODEL_DIR="${MODEL_DIR:-$HOME/models}"
MODELS="${MODELS:-Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-1.5B-Instruct}"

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
[ -x "$VENV/bin/python" ] || uv venv -q --clear --managed-python -p 3.12 "$VENV"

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

mkdir -p "$MODEL_DIR"
for model in $MODELS; do
  dest="$MODEL_DIR/$(basename "$model" | tr '[:upper:]' '[:lower:]')"
  if ls "$dest"/*.safetensors >/dev/null 2>&1; then
    log "model $model already at $dest"
  else
    log "downloading $model -> $dest"
    # repeat --include per pattern: extra bare args are parsed as FILENAMES and disable --include
    "$VENV/bin/hf" download "$model" --include "*.safetensors" --include "*.json" --include "tokenizer*" \
      --local-dir "$dest"
  fi
done

# Pack the venv into one archive. On a freshly switched GPU machine, reading ~70k small files from the synced
# Studio disk takes minutes (lazy fetch); one sequential archive → local disk is much faster (scripts/stage_env.sh).
ARCHIVE="$HOME/cache/sglang-venv.tar.zst"
mkdir -p "$(dirname "$ARCHIVE")"
if [ ! -f "$ARCHIVE" ] || [ -n "$(find "$VENV" -newer "$ARCHIVE" -print -quit)" ]; then
  log "packing venv -> $ARCHIVE"
  tar -C "$(dirname "$VENV")" -cf - "$(basename "$VENV")" | zstd -q -T0 -3 -f -o "$ARCHIVE.tmp"
  mv "$ARCHIVE.tmp" "$ARCHIVE"
else
  log "archive up to date: $ARCHIVE"
fi
ls -lh "$ARCHIVE"

log "done. versions:"
"$VENV/bin/python" -c "import sglang, torch; print('sglang', sglang.__version__, '| torch', torch.__version__, '| cuda build', torch.version.cuda)"
du -sh "$MODEL_DIR"/* 2>/dev/null

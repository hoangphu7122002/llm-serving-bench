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

log "venv: $VENV (python 3.12)"
[ -x "$VENV/bin/python" ] || uv venv -q -p 3.12 "$VENV"

if "$VENV/bin/python" -c "import sglang, sys; sys.exit(sglang.__version__ != '$SGLANG_VERSION')" 2>/dev/null; then
  log "sglang $SGLANG_VERSION already installed"
else
  log "installing sglang==$SGLANG_VERSION (large: torch + CUDA wheels)"
  # --prerelease=allow: sglang 0.5.20 pins cuda-tile==1.6.0rc5 (sdist-only pre-release)
  uv pip install -q -p "$VENV" --prerelease=allow "sglang==$SGLANG_VERSION" "huggingface_hub[cli]"
fi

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

log "done. versions:"
"$VENV/bin/python" -c "import sglang, torch; print('sglang', sglang.__version__, '| torch', torch.__version__, '| cuda build', torch.version.cuda)"
du -sh "$MODEL_DIR"/* 2>/dev/null

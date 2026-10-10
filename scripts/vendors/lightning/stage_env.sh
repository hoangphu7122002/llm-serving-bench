#!/usr/bin/env bash
# Stage an engine's venv onto the GPU machine's local disk. Run first thing after switching to a GPU.
#
#   bash scripts/vendors/lightning/stage_env.sh              # SGLang; idempotent; prints the python to use
#   ENGINE=vllm bash scripts/vendors/lightning/stage_env.sh  # vLLM (archive from `ENGINE=vllm setup_studio.sh`)
#
# Why: the Studio disk (/teamspace/studios/this_studio) is synced between machines and fetched lazily, so the
# first import of an 8.7 GB / 70k-file venv on a fresh machine took ~4.5 min (T4, 2026-09-26). The archive built
# by setup_studio.sh is read sequentially and extracted to local disk instead. See docs/notes/01.
#
# Output: /tmp/venvs/<engine> (local, lost on machine switch — that's fine, re-stage next time)
set -euo pipefail

ENGINE="${ENGINE:-sglang}"   # sglang | vllm
ARCHIVE="${ARCHIVE:-$HOME/cache/$ENGINE-venv.tar.zst}"
LOCAL_ROOT="${LOCAL_ROOT:-/tmp/venvs}"
LOCAL_VENV="$LOCAL_ROOT/$ENGINE"

if [ -x "$LOCAL_VENV/bin/python" ] && [ "$LOCAL_VENV/.staged" -nt "$ARCHIVE" ]; then
  echo "[stage] already staged: $LOCAL_VENV" >&2
else
  [ -f "$ARCHIVE" ] || { echo "[stage] no archive at $ARCHIVE — run ENGINE=$ENGINE scripts/vendors/lightning/setup_studio.sh on CPU first" >&2; exit 1; }
  start=$(date +%s)
  rm -rf "$LOCAL_VENV"; mkdir -p "$LOCAL_ROOT"
  zstd -q -d -T0 -c "$ARCHIVE" | tar -C "$LOCAL_ROOT" -xf -
  touch "$LOCAL_VENV/.staged"
  echo "[stage] extracted $(du -sh "$LOCAL_VENV" | cut -f1) in $(( $(date +%s) - start ))s -> $LOCAL_VENV" >&2
fi
echo "$LOCAL_VENV/bin/python"

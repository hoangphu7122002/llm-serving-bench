#!/usr/bin/env bash
# Shared helpers for scripts/session3/*.sh — `source` it, don't run it.
#
# Gives every step: strict mode, repo root as cwd, the env defaults below, and
#   log MSG            timestamped line          cli NAME ARGS…    PYTHONPATH=src python -m cli.NAME ARGS…
#   steps ARGS…        scripts/session_steps.py  engine_python    export ENGINE_PYTHON (skipped when DRY=1)
#   begin STEP        skip the step if .done/STEP exists (FORCE=1 redoes)
#   finish_step        mark the step done        load_env          source the winner's env (configs/best.env), if any
# Env (all optional): SESSION_DIR (default results/session3/$SESSION_ID) · DRY=1 (fake engine, no GPU steps) ·
#   PROBE_EXP · BASE_EXP · BEST_TEMPLATE · PYTHON_CMD (default "uv run python", what the Makefile uses) · FORCE=1
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

DRY="${DRY:-0}"
SESSION_ID="${SESSION_ID:-$(date +%Y%m%d-%H%M)}"
SESSION_DIR="${SESSION_DIR:-results/session3/$SESSION_ID}"
PROBE_EXP="${PROBE_EXP:-config/experiments/g3-probe-v2.yaml}"
BASE_EXP="${BASE_EXP:-config/experiments/g3-capacity-baseline.yaml}"
BEST_TEMPLATE="${BEST_TEMPLATE:-config/experiments/g3-capacity-best.yaml}"
read -r -a PYTHON_CMD <<<"${PYTHON_CMD:-uv run python}"
mkdir -p "$SESSION_DIR/configs" "$SESSION_DIR/.done"

log() { printf '\n[session3 %s] %s\n' "$(date +%H:%M:%S)" "$*"; }
cli() { local m="$1"; shift; PYTHONPATH=src "${PYTHON_CMD[@]}" -m "cli.$m" "$@"; }
steps() { PYTHONPATH=src "${PYTHON_CMD[@]}" scripts/session_steps.py "$@"; }
begin() {
  STEP_NAME="$1"
  if [ -e "$SESSION_DIR/.done/$STEP_NAME" ] && [ "${FORCE:-0}" != "1" ]; then
    log "skip $STEP_NAME (done; FORCE=1 to redo)"; exit 0
  fi
  log "start $STEP_NAME"
}
engine_python() {  # the staged SGLang venv's python; not needed (and not staged) in a dry run
  [ "$DRY" = "1" ] && return 0
  export ENGINE_PYTHON="${ENGINE_PYTHON:-$(bash scripts/vendors/lightning/stage_env.sh)}"
  export BENCH_GPU="${BENCH_GPU:-L4}" BENCH_PLATFORM="${BENCH_PLATFORM:-lightning-gcp}"
}
finish_step() { touch "$SESSION_DIR/.done/$STEP_NAME"; log "done $STEP_NAME"; }
load_env() { [ -f "$SESSION_DIR/configs/best.env" ] && source "$SESSION_DIR/configs/best.env" || true; }

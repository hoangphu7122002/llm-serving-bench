#!/usr/bin/env bash
# Shared helpers for scripts/session4/*.sh — `source` it, don't run it. Same shape as scripts/session3/_lib.sh.
#
# Gives every step: strict mode, repo root as cwd, the env defaults below, and
#   log MSG            timestamped line          cli NAME ARGS…    PYTHONPATH=src python -m cli.NAME ARGS…
#   steps ARGS…        scripts/session_steps.py  steps4 ARGS…      scripts/session4_steps.py
#   engine_python      export ENGINE_PYTHON (skipped when DRY=1)
#   begin STEP         skip the step if .done/STEP exists (FORCE=1 redoes)
#   finish_step        mark the step done        load_env          source the winner's env (configs/best.env)
#   cleanup_engines    kill any SGLang server a killed step left behind (not in a dry run)
# Env (all optional): SESSION_DIR (default results/session4/$SESSION_ID) · DRY=1 (fake engine) · SESSION_DEADLINE
#   (epoch s; steps that no longer fit are skipped, not marked done) · SESSION_EXP · PROBE_EXP · BEST_TEMPLATE ·
#   CACHE_ON_TEMPLATE · CACHE_OFF_TEMPLATE · QUALITY_CORPUS_DIR · VALIDATION_MEASURE_S / VALIDATION_MAX_U ·
#   CACHE_MEASURE_S / CACHE_MAX_U · PYTHON_CMD (default "uv run python") · FORCE=1
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

DRY="${DRY:-0}"
SESSION_ID="${SESSION_ID:-$(date +%Y%m%d-%H%M)}"
SESSION_DIR="${SESSION_DIR:-results/session4/$SESSION_ID}"
SESSION_EXP="${SESSION_EXP:-config/experiments/g4-session.yaml}"
PROBE_EXP="${PROBE_EXP:-config/experiments/g4-probe.yaml}"
BEST_TEMPLATE="${BEST_TEMPLATE:-config/experiments/g4-capacity-best.yaml}"
CACHE_ON_TEMPLATE="${CACHE_ON_TEMPLATE:-config/experiments/g4-prefix-cache-on.yaml}"
CACHE_OFF_TEMPLATE="${CACHE_OFF_TEMPLATE:-config/experiments/g4-prefix-cache-off.yaml}"
QUALITY_REFERENCE="${QUALITY_REFERENCE:-bf16}"     # quality label the others are scored against
ANSWERS_REFERENCE="${ANSWERS_REFERENCE:-bf16}"     # probe variant the load-test answers are paired with
FALLBACK_VARIANT="${FALLBACK_VARIANT:-bf16}"       # "winner" when the probe produced nothing
read -r -a PYTHON_CMD <<<"${PYTHON_CMD:-uv run python}"
mkdir -p "$SESSION_DIR/configs" "$SESSION_DIR/.done" "$SESSION_DIR/report"

log() { printf '\n[session4 %s] %s\n' "$(date +%H:%M:%S)" "$*"; }
cli() { local m="$1"; shift; PYTHONPATH=src "${PYTHON_CMD[@]}" -m "cli.$m" "$@"; }
steps() { PYTHONPATH=src "${PYTHON_CMD[@]}" scripts/session_steps.py "$@"; }
steps4() { PYTHONPATH=src "${PYTHON_CMD[@]}" scripts/session4_steps.py "$@"; }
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
cleanup_engines() {  # a step killed by its time bound leaves its engine (own process group) on the GPU
  [ "$DRY" = "1" ] && return 0
  pkill -f "sglang.launch_server" 2>/dev/null && log "killed a leftover SGLang server" || true
}

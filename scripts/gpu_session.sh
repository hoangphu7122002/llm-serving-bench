#!/usr/bin/env bash
# GPU session 3 driver — run ON the Studio (normally via scripts/gpu_session_watch.py, in tmux). One L4 start.
#
#   bash scripts/gpu_session.sh                       # the real session (cap: the watcher stops it at 2 h 15)
#   DRY_RUN=1 PROBE_EXP=… BASE_EXP=… BEST_TEMPLATE=… bash scripts/gpu_session.sh   # fake engine, laptop, no GPU
#
# Steps (each result is written incrementally; re-running with the same SESSION_ID resumes):
#   0 record   git log -1, `sglang.launch_server --help` (flag names on this version), nvidia-smi
#   F6 probe   make probe EXP=$PROBE_EXP  → make winner → configs from winner.json (session_steps.py)
#   F7 quality bf16 winner vs FP8 winner (mem-fraction-static 0.42 each, side by side), KL + bf16-vs-bf16 noise floor
#   F8 capacity make capacity: bf16 baseline, best (bf16 winner), best + FP8 only if KL is within the noise verdict
#   validate   one closed-loop run at the predicted U of the best config (real think time, ~15 min)
#
# Outputs: results/session3/$SESSION_ID/{probe,winner.json,configs,quality.json,capacity-*,validate,…},
#          log ~/session3.log (SESSION_LOG), marker results/session3/$SESSION_ID/DONE or FAILED.
# DRY_RUN=1 runs probe → winner → capacity (bf16 baseline + best) only: no --help, no F7 quality, no validation.
set -uo pipefail
cd "$(dirname "$0")/.."

DRY_RUN="${DRY_RUN:-0}"
SESSION_ID="${SESSION_ID:-$(date +%Y%m%d-%H%M)}"
SESSION_DIR="${SESSION_DIR:-results/session3/$SESSION_ID}"
SESSION_LOG="${SESSION_LOG:-$HOME/session3.log}"
PROBE_EXP="${PROBE_EXP:-config/experiments/g3-probe-backends.yaml}"
BASE_EXP="${BASE_EXP:-config/experiments/g3-capacity-baseline.yaml}"
BEST_TEMPLATE="${BEST_TEMPLATE:-config/experiments/g3-capacity-best.yaml}"
# same interpreter the Makefile uses; override in tests with PYTHON_CMD="python"
read -r -a PYTHON_CMD <<<"${PYTHON_CMD:-uv run python}"
mkdir -p "$SESSION_DIR/configs"
rm -f "$SESSION_DIR/DONE" "$SESSION_DIR/FAILED"
exec > >(tee -a "$SESSION_LOG") 2>&1

STEP="start"
log() { printf '\n[session3 %s] %s\n' "$(date +%H:%M:%S)" "$*"; }
cli() { local m="$1"; shift; PYTHONPATH=src "${PYTHON_CMD[@]}" -m "cli.$m" "$@"; }
steps() { PYTHONPATH=src "${PYTHON_CMD[@]}" scripts/session_steps.py "$@"; }
finish() {
  local code=$?
  if [ "$code" -eq 0 ] && [ "$STEP" = "done" ]; then touch "$SESSION_DIR/DONE"; log "DONE"
  else echo "step=$STEP exit=$code" >"$SESSION_DIR/FAILED"; log "FAILED at step '$STEP' (exit $code)"; fi
}
trap finish EXIT
trap 'exit 130' INT TERM
set -e

STEP="record"; log "record environment (dry run: $DRY_RUN)"
git log -1 | tee "$SESSION_DIR/git-log.txt"
if [ "$DRY_RUN" != "1" ]; then
  export ENGINE_PYTHON="${ENGINE_PYTHON:-$(bash scripts/stage_env.sh)}"
  export BENCH_GPU="${BENCH_GPU:-L4}" BENCH_PLATFORM="${BENCH_PLATFORM:-lightning-gcp}"
  nvidia-smi | tee "$SESSION_DIR/nvidia-smi.txt"
  "$ENGINE_PYTHON" -m sglang.launch_server --help >"$SESSION_DIR/sglang-help.txt" 2>&1 || true
  [ -s "$SESSION_DIR/sglang-help.txt" ] || { echo "no sglang --help output"; exit 1; }
  # flags this session passes must exist in the installed version; fail in seconds, not after the probe
  for flag in attention-backend sampling-backend kv-cache-dtype mem-fraction-static chunked-prefill-size; do
    grep -q -- "--$flag" "$SESSION_DIR/sglang-help.txt" || { echo "flag --$flag missing in this sglang"; exit 1; }
  done
fi

STEP="probe"; log "F6 probe $PROBE_EXP"
cli probe "$PROBE_EXP" --run-dir "$SESSION_DIR/probe"
STEP="winner"; log "winner"
cli winner "$SESSION_DIR/probe"
STEP="configs"
steps configs --winner "$SESSION_DIR/probe/winner.json" --probe-exp "$PROBE_EXP" \
  --template "$BEST_TEMPLATE" --out "$SESSION_DIR/configs"
# the winner's per-variant `_env` (e.g. SGLang overrides) applies to every engine that follows
# shellcheck disable=SC1091
source "$SESSION_DIR/configs/best.env"

FP8_OK=0
if [ "$DRY_RUN" != "1" ]; then
  STEP="quality"; log "F7 bf16 winner vs FP8 winner (+ noise floor)"
  steps quality --f7 "$SESSION_DIR/configs/f7.json" --out "$SESSION_DIR"
  steps fp8-ok "$SESSION_DIR/quality.json" && FP8_OK=1
fi

STEP="capacity-baseline"; log "F8 capacity: baseline (triton-pytorch, bf16)"
cli capacity "$BASE_EXP" --run-dir "$SESSION_DIR/capacity-baseline"
STEP="capacity-best"; log "F8 capacity: best config (bf16)"
cli capacity "$SESSION_DIR/configs/capacity-best.yaml" --run-dir "$SESSION_DIR/capacity-best"
BEST=capacity-best
if [ "$FP8_OK" = "1" ]; then
  STEP="capacity-best-fp8"; log "F8 capacity: best config + FP8 (KL within noise)"
  cli capacity "$SESSION_DIR/configs/capacity-best-fp8.yaml" --run-dir "$SESSION_DIR/capacity-best-fp8"
  BEST=capacity-best-fp8
fi
echo "$BEST" >"$SESSION_DIR/best.txt"

if [ "$DRY_RUN" != "1" ]; then
  STEP="validate"; log "closed-loop validation of $BEST at its predicted U"
  steps validate --capacity-json "$SESSION_DIR/$BEST/capacity.json" \
    --experiment "$SESSION_DIR/configs/$BEST.yaml" --out "$SESSION_DIR/configs/validation.yaml"
  cli run "$SESSION_DIR/configs/validation.yaml" --run-dir "$SESSION_DIR/validate"
fi

log "summary"; cat "$SESSION_DIR"/capacity-*/capacity.json
STEP="done"

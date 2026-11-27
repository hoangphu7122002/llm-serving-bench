#!/usr/bin/env bash
# Shared helpers of every step in scripts/ops/steps/ — `source` it, don't run it. (Merge of the former
# scripts/session3/_lib.sh and scripts/session4/_lib.sh.)
#
# Gives every step: strict mode, repo root as cwd, the plan's params as env defaults, and
#   log MSG            timestamped line          cli NAME ARGS…    PYTHONPATH=src python -m cli.NAME ARGS…
#   steps ARGS…        scripts/ops/plan_steps.py     engine_python [KIND]  export ENGINE_PYTHON: the staged venv's python
#                      (KIND sglang by default | vllm | trtllm; skipped when DRY=1; a missing vllm archive stops the step;
#                      ENGINE_PYTHON_<KIND>, e.g. ENGINE_PYTHON_VLLM, names a ready venv instead of staging — Modal)
#   begin STEP         skip the step if .done/STEP exists (FORCE=1 redoes)
#   validate_source    VALIDATE_FROM → SRC + BEST   lora_verdict_file  this session's LoRA preflight verdict
#   finish_step        mark the step done        load_env          source the winner's env (configs/best.env), if any
#   cleanup_engines    kill any SGLang / vLLM server or replica router a killed step left behind (not in a dry run)
# Env: PLAN (name of configs/plans/<family>/<name>.yaml; required, run_plan.sh sets it) · SESSION_ID (default timestamp) ·
#   SESSION_NO (GPU-session number, default = the plan's) · SESSION_DIR (default results/runs/${SESSION_ID}_session${SESSION_NO}_$PLAN) ·
#   DRY=1 (fake engine, no push) · SESSION_DEADLINE (epoch s; steps that no longer fit are skipped, not marked done) ·
#   FORCE=1 · REUSE_FROM (earlier run dirs: quality / probe reuse their valid results) ·
#   LORA_ROOT (adapters, default ~/loras) · LORA_BASE_FILE (lora-base.json; default: found by LORA_BASE_FROM) ·
#   PYTHON_CMD (default "uv run python", what the Makefile uses) · and every key of the plan's `params:`
#   (PROBE_EXP, BASE_EXP, SESSION_EXP, … — an env value wins over the plan's default).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."

PLAN="${PLAN:?PLAN is not set (run: bash scripts/ops/run_plan.sh <plan>, or PLAN=<plan> bash scripts/ops/steps/<step>.sh)}"
DRY="${DRY:-0}"
SESSION_ID="${SESSION_ID:-$(date +%Y%m%d-%H%M)}"
read -r -a PYTHON_CMD <<<"${PYTHON_CMD:-uv run python}"
# the plan's steps / params as shell: PLAN_STEPS … and `: "${KEY:=default}"; export KEY` for each param
eval "$(PYTHONPATH=src "${PYTHON_CMD[@]}" scripts/ops/plan_steps.py plan-env "$PLAN")"
SESSION_DIR="${SESSION_DIR:-results/runs/${SESSION_ID}_session${SESSION_NO}_$PLAN}"
# a dry run must never write into the repo's results/ (runs.csv, default run dirs): keep it inside the session
[ "$DRY" = "1" ] && export BENCH_RESULTS_DIR="${BENCH_RESULTS_DIR:-$SESSION_DIR/.dry-results}"
export PLAN SESSION_ID SESSION_NO SESSION_DIR BENCH_PLAN="$PLAN"
# random LoRA adapters (plans lora-*): <root>/r<rank>/a<i>; a dry run keeps them out of ~/loras
if [ "$DRY" = "1" ]; then LORA_ROOT="${LORA_ROOT:-$SESSION_DIR/.dry-loras}"; else LORA_ROOT="${LORA_ROOT:-$HOME/loras}"; fi
export LORA_ROOT
mkdir -p "$SESSION_DIR/configs" "$SESSION_DIR/.done" "$SESSION_DIR/report"
echo "$PLAN" >"$SESSION_DIR/PLAN.txt"

log() { printf '\n[%s %s] %s\n' "$PLAN" "$(date +%H:%M:%S)" "$*"; }
cli() { local m="$1"; shift; PYTHONPATH=src "${PYTHON_CMD[@]}" -m "cli.$m" "$@"; }
steps() { PYTHONPATH=src "${PYTHON_CMD[@]}" scripts/ops/plan_steps.py "$@"; }
begin() {
  STEP_NAME="$1"
  if [ -e "$SESSION_DIR/.done/$STEP_NAME" ] && [ "${FORCE:-0}" != "1" ]; then
    log "skip $STEP_NAME (done; FORCE=1 to redo)"; exit 0
  fi
  log "start $STEP_NAME"
}
engine_python() {  # the staged venv's python (KIND = sglang | vllm); not needed (and not staged) in a dry run
  [ "$DRY" = "1" ] && return 0
  local kind="${1:-sglang}" py var
  var="ENGINE_PYTHON_$(printf %s "$kind" | tr '[:lower:]' '[:upper:]')"
  if [ -n "${!var:-}" ]; then  # a platform that bakes the venvs into its image (Modal) names each kind's python
    [ -x "${!var}" ] || { log "FATAL: $var=${!var} is not executable"; exit 1; }
    export ENGINE_PYTHON="${!var}"
  elif [ "$kind" = sglang ]; then
    export ENGINE_PYTHON="${ENGINE_PYTHON:-$(ENGINE=sglang bash src/ops/lightning/stage_env.sh)}"
  else  # another engine's venv: no archive = fail this step now (not an empty python minutes later)
    py="$(ENGINE="$kind" bash src/ops/lightning/stage_env.sh)" || {
      log "FATAL: no $kind venv: on the Studio (CPU) run  ENGINE=$kind SLIM=1 bash src/ops/lightning/setup_studio.sh"; exit 1; }
    export ENGINE_PYTHON="${ENGINE_PYTHON:-$py}"
  fi
  export BENCH_GPU="${BENCH_GPU:-L4}" BENCH_PLATFORM="${BENCH_PLATFORM:-lightning-gcp}"
}
validate_source() {  # VALIDATE_FROM → SRC (run dir) + BEST (its capacity result / config name); sources its env
  SRC="$SESSION_DIR"
  case "$VALIDATE_FROM" in
  best-txt) BEST="$(cat "$SESSION_DIR/best.txt")" ;;
  capacity-best) BEST=capacity-best ;;
  */*)  # an earlier run dir: its capacity-best result, config and env (plans validate-*, lora-*)
    SRC="$VALIDATE_FROM"; BEST=capacity-best
    [ "$DRY" = 1 ] && [ -n "${DRY_EARLIER_RUN:-}" ] && SRC="$DRY_EARLIER_RUN"  # fake engine, not the real run
    [ -f "$SRC/configs/best.env" ] && source "$SRC/configs/best.env" ;;
  *) echo "unknown VALIDATE_FROM=$VALIDATE_FROM (best-txt|capacity-best|<run dir>)"; exit 2 ;;
  esac
  return 0  # a missing best.env is fine (set -e must not see the failed test above)
}
lora_verdict_file() {  # lora-base.json of this session's LoRA preflight plan ($LORA_BASE_FROM), or nothing
  [ -n "${LORA_BASE_FILE:-}" ] && { echo "$LORA_BASE_FILE"; return 0; }
  ls -d "$(dirname "$SESSION_DIR")/${SESSION_ID}"_session*_"${LORA_BASE_FROM}"/lora-base.json 2>/dev/null | head -1 || true
}
finish_step() { touch "$SESSION_DIR/.done/$STEP_NAME"; log "done $STEP_NAME"; }
load_env() { [ -f "$SESSION_DIR/configs/best.env" ] && source "$SESSION_DIR/configs/best.env" || true; }
kill_own() {  # kill_own <pgrep -f pattern>: only processes of THIS session (SESSION_ID in their environment);
  # never a pattern kill box-wide: on the shared L40S box (2026-11-27) `pkill -f "vllm.entrypoints|VLLM::"` killed
  # law-rag's vLLM servers on GPU1. Engines inherit SESSION_ID from the session, other users' processes do not.
  local p pids=""
  [ -n "${SESSION_ID:-}" ] || { log "kill_own: no SESSION_ID, nothing killed ($1)"; return 1; }
  for p in $(pgrep -f "$1" 2>/dev/null); do
    [ "$p" = "$$" ] && continue
    tr '\0' '\n' < "/proc/$p/environ" 2>/dev/null | grep -qx "SESSION_ID=$SESSION_ID" && pids="$pids $p"
  done
  [ -n "$pids" ] || return 1
  kill $pids 2>/dev/null || true
}
cleanup_engines() {  # a step killed by its time bound leaves its engine (own process group) on the GPU
  [ "$DRY" = "1" ] && return 0
  kill_own "sglang.launch_server" && log "killed a leftover SGLang server" || true
  # its scheduler / detokenizer children are renamed "sglang::…" (setproctitle): a SIGKILLed parent leaves them on the
  # GPU (two engines per container in the PD / replica plans: both must go before the next step loads)
  kill_own "sglang::" && log "killed leftover SGLang workers" || true
  # vLLM: the API server, and its EngineCore worker (renamed "VLLM::EngineCore" by setproctitle)
  kill_own "vllm.entrypoints|VLLM::" && log "killed a leftover vLLM server" || true
  # TensorRT-LLM (note 22): `python -m tensorrt_llm.commands.serve` (or the trtllm-serve script) and its MPI workers
  kill_own "tensorrt_llm.commands.serve|trtllm-serve" && log "killed a leftover TensorRT-LLM server" || true
  kill_own "cli.route" && log "killed a leftover replica router" || true
  kill_own "sglang_router" && log "killed a leftover sglang_router" || true  # plan l40s-box-routing, arm sglang-ca
  # NVIDIA Dynamo (plan dynamo-a100): the launcher, its frontend, its vLLM workers and the metrics scraper
  kill_own "dynamo.frontend|dynamo.vllm|src/ops/dynamo/" && log "killed a leftover Dynamo process" || true
}

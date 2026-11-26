#!/usr/bin/env bash
# run_plan.sh <plan> — run configs/plans/<family>/<plan>.yaml: its steps in order, each from scripts/ops/steps/<step>.sh.
#   bash scripts/ops/run_plan.sh quant-cache                 real run (one GPU start; the vendor's watcher enforces the time cap)
#   DRY=1 bash scripts/ops/run_plan.sh quant-cache           fake engine (plan_steps.write_dry_configs), no push; `make dry PLAN=…`
# A failed step NEVER ends the run: it is logged in $SESSION_DIR/steps.txt and the next step runs (each step reads
# what the earlier ones left and falls back). Plans with deadline_guard: true also bound every non-final step with
# `timeout` to end margin_s before SESSION_DEADLINE (epoch s), so the final steps (report, push) always run.
# Env: SESSION_ID · SESSION_NO · SESSION_DIR (default results/runs/${SESSION_ID}_session${SESSION_NO}_$PLAN) · SESSION_LOG
#   (default ~/<plan>.log) · SESSION_DEADLINE · DRY · FORCE · PYTHON_CMD · the plan's params (see _lib.sh) ·
#   PUSH_EVERY_STEP (default 1: after each non-final step, push the run to the HF runs repo in the background,
#   log in $SESSION_DIR/push.log; never blocks or fails a step; off in a dry run unless PUSH_CMD is set).
# Outputs: $SESSION_DIR/{steps.txt, PLAN.txt, DONE | FAILED, HF.txt after a push}; DONE = the end was reached,
#   FAILED = the driver itself died. Re-running with the same SESSION_ID resumes (finished steps are skipped).
# BENCH_RESUME=1 (set by the Modal session entry, src/ops/modal/app.py; unset = all of the above unchanged):
#   a restart of the SAME launch (BENCH_LAUNCH_ID) after a preemption — $SESSION_DIR/resume.json says so — keeps the
#   cost cap of the FIRST start (SESSION_DEADLINE = first start + BENCH_HOURS), skips the non-final steps already
#   `ok` in steps.txt, logs "RESUMED after preemption" and adds a `resume restart=N left_min=M` line to steps.txt;
#   validate re-reads its finished levels from disk (cli.run). A run with DONE is not run again.
PLAN="${1:?usage: bash scripts/ops/run_plan.sh <plan>  (plans: configs/plans/*/*.yaml)}"
export PLAN
if [ "${DRY:-0}" = 1 ] && [ -z "${PROBE_EXP:-}" ]; then  # `make dry`: fake-engine experiments (tests pass their own)
  export DRY_CONFIGS="$(mktemp -d)"
  eval "$(PYTHONPATH=src ${PYTHON_CMD:-uv run python} "$(dirname "$0")/plan_steps.py" dry-configs --out "$DRY_CONFIGS")"
fi
source "$(dirname "$0")/steps/_lib.sh"
SESSION_LOG="${SESSION_LOG:-$HOME/$PLAN.log}"
BENCH_RESUMED=0 RESUME_SKIP=""
if [ "${BENCH_RESUME:-0}" = 1 ]; then  # Modal: a restart after a preemption resumes, never repeats or extends
  if [ -n "${BENCH_LAUNCH_ID:-}" ] && [ -n "${BENCH_HOURS:-}" ] && r="$(steps resume-init --session-dir "$SESSION_DIR" \
      --launch-id "$BENCH_LAUNCH_ID" --hours "$BENCH_HOURS" --steps "$PLAN_STEPS" --final-steps "$PLAN_FINAL_STEPS")"
  then eval "$r"
  else log "WARNING: resume-init failed or no BENCH_LAUNCH_ID/BENCH_HOURS: no resume, the deadline as given" | tee -a "$SESSION_LOG"; fi
  if [ "${RESUME_ALREADY_DONE:-0}" = 1 ]; then
    log "run already DONE ($SESSION_DIR/DONE): nothing is run again" | tee -a "$SESSION_LOG"; exit 0
  fi
fi
rm -f "$SESSION_DIR/DONE" "$SESSION_DIR/FAILED"
exec > >(tee -a "$SESSION_LOG") 2>&1
if [ "$BENCH_RESUMED" = 1 ]; then
  log "RESUMED after preemption (restart $BENCH_RESTARTS): $RESUME_LEFT_MIN min left of the ${BENCH_HOURS} h cap;" \
    "ok before: ${RESUME_SKIP:-none}; finished validate levels: ${RESUME_LEVELS:-none}"
  echo "resume restart=$BENCH_RESTARTS left_min=$RESUME_LEFT_MIN" >>"$SESSION_DIR/steps.txt"
fi
STEP=start
trap 'c=$?; if [ $c -eq 0 ] && [ "$STEP" = done ]; then touch "$SESSION_DIR/DONE"; log DONE; else echo "step=$STEP exit=$c" >"$SESSION_DIR/FAILED"; log "FAILED at $STEP (exit $c)"; fi' EXIT
trap 'exit 130' INT TERM
TIMEOUT="$(command -v timeout || true)"
PUSH_PID=""
bg_push() {  # heavy files → HF runs repo while the next step runs: a stop mid-plan loses at most one step
  [ "${PUSH_EVERY_STEP:-1}" = 1 ] || return 0
  [ "$DRY" = 1 ] && [ -z "${PUSH_CMD:-}" ] && return 0
  if [ -n "$PUSH_PID" ] && kill -0 "$PUSH_PID" 2>/dev/null; then return 0; fi  # previous push still uploading
  ( ${PUSH_CMD:-${PYTHON_CMD[*]} scripts/data/data_hub.py push-run --session} "$SESSION_DIR" >>"$SESSION_DIR/push.log" 2>&1 \
      || echo "[push $(date +%H:%M:%S)] failed (the final push step retries)" >>"$SESSION_DIR/push.log" ) &
  PUSH_PID=$!
}
for s in $PLAN_STEPS; do
  STEP=$s; t0=$(date +%s); rc=0
  if [[ " $PLAN_FINAL_STEPS " == *" $s "* ]] && [ -n "$PUSH_PID" ]; then wait "$PUSH_PID" 2>/dev/null || true; fi
  if [ "$DRY" = 1 ] && [[ " $PLAN_DRY_SKIP " == *" $s "* ]]; then log "DRY: skip $s"; continue; fi
  if [ "$BENCH_RESUMED" = 1 ] && [[ " $RESUME_SKIP " == *" $s "* ]]; then log "skip $s (ok before the restart)"; continue; fi
  if [ "$PLAN_GUARD" = 1 ] && [ -n "${SESSION_DEADLINE:-}" ] && [[ " $PLAN_FINAL_STEPS " != *" $s "* ]]; then
    left=$(( ${SESSION_DEADLINE%.*} - t0 - PLAN_MARGIN_S ))
    if [ "$left" -le 0 ]; then
      log "$s skipped: deadline reached"; echo "$s skipped (deadline) 0 s" >>"$SESSION_DIR/steps.txt"; continue
    fi
    if [ -n "$TIMEOUT" ]; then "$TIMEOUT" -k 30 "$left" bash "scripts/ops/steps/$s.sh" || rc=$?
    else bash "scripts/ops/steps/$s.sh" || rc=$?; fi
  else
    bash "scripts/ops/steps/$s.sh" || rc=$?
  fi
  if [ "$PLAN_GUARD" = 1 ]; then cleanup_engines; fi
  if [ "$rc" -eq 124 ]; then st="killed at its time bound"
  elif [ "$rc" -ne 0 ]; then st="failed (exit $rc)"
  elif [ -e "$SESSION_DIR/.done/$s" ]; then st=ok
  else st="skipped (time)"; fi
  [ "$st" = ok ] || log "WARNING: $s $st — the run goes on"
  echo "$s $st $(( $(date +%s) - t0 )) s" >>"$SESSION_DIR/steps.txt"
  [[ " $PLAN_FINAL_STEPS " == *" $s "* ]] || bg_push
done
[ -n "$PUSH_PID" ] && { wait "$PUSH_PID" 2>/dev/null || true; }
STEP=done

#!/usr/bin/env bash
# capacity — how many concurrent requests C (and users U, by Little's law) per SLO tier?
# Run alone:  PLAN=<plan> SESSION_DIR=results/runs/x_session<N>_<plan> bash scripts/ops/steps/capacity.sh   (GPU: ~20–45 min per config)
# Mode (plan param CAPACITY_MODE):
#   baseline-fp8 (backends)  baseline vs best (vs best + FP8)
#     Inputs:   $BASE_EXP (bf16 baseline), configs/capacity-best.yaml, configs/capacity-best-fp8.yaml (only if
#               quality.json says within_noise; without quality.json, FP8 is never used).
#     Outputs:  $SESSION_DIR/capacity-{baseline,best[,best-fp8]}/{capacity.json, summary.parquet, levels/} · best.txt
#               FP8 run is skipped (logged) when SESSION_DEADLINE leaves < ~25 min + 5 margin.
#     Read it:  best.txt names the config the validate step checks (best-fp8 if FP8 passed the quality gate, else best).
#   best-only (quant-cache)  the winner only; the bf16 baseline is known from session 3 (not re-run)
#     Inputs:   configs/capacity-best.yaml + best.env (step winner).
#     Outputs:  $SESSION_DIR/capacity-best/{capacity.json, summary.parquet, levels/, server.log, …}
#               Skipped (not done) when SESSION_DEADLINE leaves < ~45 min + margin.
#     Read it:  compare with session 3: standard C 3 / ~214 users (flashinfer-mixed bf16).
# Read it:  capacity.json per tier: c_max, mean response time r_mean_s, users_mean_z = C·(R + Z̄)/R. Each run is resumable.
source "$(dirname "$0")/_lib.sh"; begin capacity
case "$CAPACITY_MODE" in
baseline-fp8)
  load_env
  engine_python
  cli capacity "$BASE_EXP" --run-dir "$SESSION_DIR/capacity-baseline"
  cli capacity "$SESSION_DIR/configs/capacity-best.yaml" --run-dir "$SESSION_DIR/capacity-best"
  BEST=capacity-best
  FP8_RC=0; steps fp8-ok "$SESSION_DIR/quality.json" || FP8_RC=$?
  if [ "$FP8_RC" -ge 2 ]; then log "WARNING: fp8-ok crashed (rc=$FP8_RC); FP8 stays off"
  elif [ "$FP8_RC" -eq 1 ]; then :
  elif ! steps time-left --step capacity-best-fp8; then log "FP8 capacity not run (time); best stays bf16"
  else
    cli capacity "$SESSION_DIR/configs/capacity-best-fp8.yaml" --run-dir "$SESSION_DIR/capacity-best-fp8"
    BEST=capacity-best-fp8
  fi
  echo "$BEST" >"$SESSION_DIR/best.txt"
  cat "$SESSION_DIR"/capacity-*/capacity.json
  ;;
best-only)
  if ! steps time-left --step capacity; then log "capacity skipped (time)"; exit 0; fi
  load_env
  engine_python
  cli capacity "$SESSION_DIR/configs/capacity-best.yaml" --run-dir "$SESSION_DIR/capacity-best"
  cat "$SESSION_DIR/capacity-best/capacity.json"
  ;;
*) echo "unknown CAPACITY_MODE=$CAPACITY_MODE (baseline-fp8|best-only)"; exit 2 ;;
esac
finish_step

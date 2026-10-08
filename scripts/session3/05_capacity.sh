#!/usr/bin/env bash
# 05 capacity — how many concurrent requests C (and users U, by Little's law) per SLO tier: baseline vs best?
# Run alone:  SESSION_DIR=results/session3/x bash scripts/session3/05_capacity.sh   (GPU: ~20–30 min per config)
# Inputs:   $BASE_EXP (bf16 baseline), configs/capacity-best.yaml, configs/capacity-best-fp8.yaml (only if
#           quality.json says within_noise; without quality.json, FP8 is never used).
# Outputs:  $SESSION_DIR/capacity-{baseline,best[,best-fp8]}/{capacity.json, summary.parquet, levels/} · best.txt
#           FP8 run is skipped (logged) when SESSION_DEADLINE leaves < ~25 min + 5 margin.
# Read it:  capacity.json per tier: C_max, mean response time R, U = C·(R + Z̄)/R. best.txt names the config the
#           validation step checks (best-fp8 if FP8 passed the quality gate, else best). Each run is resumable.
source "$(dirname "$0")/_lib.sh"; begin 05_capacity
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
finish_step

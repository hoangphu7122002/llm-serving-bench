#!/usr/bin/env bash
# 06 validate — does the predicted number of users really hold the SLO in a closed loop with real think time?
# Run alone:  SESSION_DIR=results/session3/x bash scripts/session3/06_validate.sh   (GPU: ~15 min)
# Inputs:   best.txt + $SESSION_DIR/<best>/capacity.json from step 05 → U = Little's-law users (standard tier).
# Outputs:  configs/validation.yaml · $SESSION_DIR/validate/{summary.parquet, levels/U=<U>.json, …}
# Read it:  levels/U=<U>.json "attainment" per tier: standard ≥ 0.90 → the prediction holds; clearly lower → the
#           open question for the report (think-time model or Little's assumptions). Skipped (not marked done) when SESSION_DEADLINE leaves < ~15 min + 5 margin;
#           dry run: VALIDATION_MEASURE_S / VALIDATION_MAX_U shrink it.
source "$(dirname "$0")/_lib.sh"; begin 06_validate
if ! steps time-left --step validate; then log "validation skipped (time)"; exit 0; fi
load_env
engine_python
BEST="$(cat "$SESSION_DIR/best.txt")"
steps validate --capacity-json "$SESSION_DIR/$BEST/capacity.json" \
  --experiment "$SESSION_DIR/configs/$BEST.yaml" --out "$SESSION_DIR/configs/validation.yaml" \
  ${VALIDATION_MEASURE_S:+--measure-s "$VALIDATION_MEASURE_S"} ${VALIDATION_MAX_U:+--max-users "$VALIDATION_MAX_U"}
cli run "$SESSION_DIR/configs/validation.yaml" --run-dir "$SESSION_DIR/validate"
finish_step

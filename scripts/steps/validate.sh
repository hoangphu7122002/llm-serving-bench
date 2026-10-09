#!/usr/bin/env bash
# validate — does the predicted number of users really hold the SLO in a closed loop with real think time?
# Run alone:  PLAN=<plan> SESSION_DIR=results/runs/x_session<N>_<plan> bash scripts/steps/validate.sh   (GPU: ~15–18 min)
# Inputs:   U = Little's-law users (standard tier) from the capacity step: backends → best.txt names the config
#           ($SESSION_DIR/<best>/capacity.json, configs/<best>.yaml); quant-cache → capacity-best/capacity.json +
#           configs/capacity-best.yaml. Plan param VALIDATE_FROM: best-txt | capacity-best.
# Outputs:  configs/validation.yaml · $SESSION_DIR/validate/{summary.parquet, levels/U=<U>.json, …}
# Read it:  one fixed level, users start mid-think (stationary_start). levels/U=<U>.json "attainment" per tier:
#           standard ≥ 0.90 → the prediction holds; clearly lower → the open question for the report (think-time model
#           or Little's assumptions). Skipped (not marked done) when SESSION_DEADLINE leaves < ~15 (backends) / ~18
#           (quant-cache) min + margin; dry run: VALIDATION_MEASURE_S / VALIDATION_MAX_U shrink it.
source "$(dirname "$0")/_lib.sh"; begin validate
if ! steps time-left --step validate; then log "validation skipped (time)"; exit 0; fi
load_env
engine_python
case "$VALIDATE_FROM" in
best-txt) BEST="$(cat "$SESSION_DIR/best.txt")" ;;
capacity-best) BEST=capacity-best ;;
*) echo "unknown VALIDATE_FROM=$VALIDATE_FROM (best-txt|capacity-best)"; exit 2 ;;
esac
steps validate --capacity-json "$SESSION_DIR/$BEST/capacity.json" \
  --experiment "$SESSION_DIR/configs/$BEST.yaml" --out "$SESSION_DIR/configs/validation.yaml" \
  ${VALIDATION_MEASURE_S:+--measure-s "$VALIDATION_MEASURE_S"} ${VALIDATION_MAX_U:+--max-users "$VALIDATION_MAX_U"}
cli run "$SESSION_DIR/configs/validation.yaml" --run-dir "$SESSION_DIR/validate"
finish_step

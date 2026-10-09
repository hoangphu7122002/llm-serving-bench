#!/usr/bin/env bash
# validate — does the predicted number of users really hold the SLO in a closed loop with real think time?
# Run alone:  PLAN=<plan> SESSION_DIR=results/runs/x_session<N>_<plan> bash scripts/steps/validate.sh   (GPU: ~15–18 min)
# Inputs:   U = Little's-law users (standard tier) from the capacity step: backends → best.txt names the config
#           ($SESSION_DIR/<best>/capacity.json, configs/<best>.yaml); quant-cache → capacity-best/capacity.json +
#           configs/capacity-best.yaml. Plan param VALIDATE_FROM: best-txt | capacity-best | <earlier run dir>
#           (validate-u: that run's capacity-best + best.env). VALIDATE_USERS=300,375,450: those levels instead of U.
#           VALIDATE_ENGINE_ARGS='{"chunked-prefill-size": 256}': flags merged over that config (JSON).
# Outputs:  configs/validation.yaml · $SESSION_DIR/validate/{summary.parquet, levels/U=<U>.json, …}
# Read it:  fixed levels (one engine start), users start mid-think (stationary_start). levels/U=<U>.json "attainment" per tier:
#           standard ≥ 0.90 → the prediction holds; clearly lower → the open question for the report (think-time model
#           or Little's assumptions). Skipped (not marked done) when SESSION_DEADLINE leaves < ~15 (backends) / ~18
#           (quant-cache) min + margin; dry run: VALIDATION_MEASURE_S / VALIDATION_MAX_U shrink it.
source "$(dirname "$0")/_lib.sh"; begin validate
if ! steps time-left --step validate; then log "validation skipped (time)"; exit 0; fi
load_env
engine_python
SRC="$SESSION_DIR"
case "$VALIDATE_FROM" in
best-txt) BEST="$(cat "$SESSION_DIR/best.txt")" ;;
capacity-best) BEST=capacity-best ;;
*/*)  # an earlier run dir: its capacity-best result, config and env (plan validate-u)
  SRC="$VALIDATE_FROM"; BEST=capacity-best
  [ "$DRY" = 1 ] && [ -n "${DRY_EARLIER_RUN:-}" ] && SRC="$DRY_EARLIER_RUN"  # fake engine, not the real run
  [ -f "$SRC/configs/best.env" ] && source "$SRC/configs/best.env" ;;
*) echo "unknown VALIDATE_FROM=$VALIDATE_FROM (best-txt|capacity-best|<run dir>)"; exit 2 ;;
esac
steps validate --capacity-json "$SRC/$BEST/capacity.json" \
  --experiment "$SRC/configs/$BEST.yaml" --out "$SESSION_DIR/configs/validation.yaml" \
  ${VALIDATION_MEASURE_S:+--measure-s "$VALIDATION_MEASURE_S"} ${VALIDATION_MAX_U:+--max-users "$VALIDATION_MAX_U"} \
  ${VALIDATE_USERS:+--users "$VALIDATE_USERS"} ${VALIDATE_ENGINE_ARGS:+--engine-args "$VALIDATE_ENGINE_ARGS"}
cli run "$SESSION_DIR/configs/validation.yaml" --run-dir "$SESSION_DIR/validate"
finish_step

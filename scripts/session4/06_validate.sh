#!/usr/bin/env bash
# 06 validation — do the predicted standard-tier users hold the SLO with real think time, in steady state?
# Run alone:  SESSION_DIR=results/session4/x bash scripts/session4/06_validate.sh   (GPU: ~18 min)
# Inputs:   capacity-best/capacity.json → U (standard tier), configs/capacity-best.yaml.
# Outputs:  configs/validation.yaml · $SESSION_DIR/validate/{summary.parquet, levels/U=<U>.json, …}
# Read it:  one fixed level (search.fixed), users start mid-think (stationary_start), 900 s window.
#           levels/U=<U>.json "attainment": standard ≥ 0.90 → the prediction holds. Skipped (not done) when the
#           deadline leaves < ~18 min + margin. Dry run: VALIDATION_MEASURE_S / VALIDATION_MAX_U shrink it.
source "$(dirname "$0")/_lib.sh"; begin 06_validate
if ! steps4 time-left --step validate; then log "validation skipped (time)"; exit 0; fi
load_env
engine_python
steps validate --capacity-json "$SESSION_DIR/capacity-best/capacity.json" \
  --experiment "$SESSION_DIR/configs/capacity-best.yaml" --out "$SESSION_DIR/configs/validation.yaml" \
  ${VALIDATION_MEASURE_S:+--measure-s "$VALIDATION_MEASURE_S"} ${VALIDATION_MAX_U:+--max-users "$VALIDATION_MAX_U"}
cli run "$SESSION_DIR/configs/validation.yaml" --run-dir "$SESSION_DIR/validate"
finish_step

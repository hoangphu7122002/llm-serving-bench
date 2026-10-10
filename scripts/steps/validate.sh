#!/usr/bin/env bash
# validate — does the predicted number of users really hold the SLO in a closed loop with real think time?
# Run alone:  PLAN=<plan> SESSION_DIR=results/runs/x_session<N>_<plan> bash scripts/steps/validate.sh   (GPU: ~15–18 min)
# Inputs:   U = Little's-law users (standard tier) from the capacity step: backends → best.txt names the config
#           ($SESSION_DIR/<best>/capacity.json, configs/<best>.yaml); quant-cache → capacity-best/capacity.json +
#           configs/capacity-best.yaml. Plan param VALIDATE_FROM: best-txt | capacity-best | <earlier run dir>
#           (validate-u: that run's capacity-best + best.env). VALIDATE_USERS=300,375,450: those levels instead of U.
#           VALIDATE_ENGINE_ARGS='{"chunked-prefill-size": 256}': flags merged over that config (JSON).
#           LoRA (plans lora-*): VALIDATE_LORA='{"rank": 16, "n": 16, "dist": "zipf", "s": 1.0}' serves adapters
#           $LORA_ROOT/r<rank>/a<i> and gives each user one; LORA_BASE_FROM=<preflight plan> reads that plan's
#           lora-base.json in this session (same SESSION_ID) and runs on its base (bf16 when FP8 + LoRA failed);
#           VALIDATE_IF_FALLBACK=1 (the preflight plan's own no-LoRA baseline): measure only on a fallback base.
# Outputs:  configs/validation.yaml · $SESSION_DIR/validate/{summary.parquet, levels/U=<U>.json, …}
# Read it:  fixed levels (one engine start), users start mid-think (stationary_start). levels/U=<U>.json "attainment" per tier:
#           standard ≥ 0.90 → the prediction holds; clearly lower → the open question for the report (think-time model
#           or Little's assumptions). Skipped (not marked done) when SESSION_DEADLINE leaves < ~15 (backends) / ~18
#           (quant-cache) min + margin; dry run: VALIDATION_MEASURE_S / VALIDATION_MAX_U shrink it.
#           The log names the LoRA base ("LoRA base: …") and why a run was skipped.
source "$(dirname "$0")/_lib.sh"; begin validate
if ! steps time-left --step validate; then log "validation skipped (time)"; exit 0; fi
BASE_FILE=""
if [ -n "${LORA_BASE_FROM:-}" ]; then
  BASE_FILE="$(lora_verdict_file)"
  if [ -n "$BASE_FILE" ] && [ -f "$BASE_FILE" ]; then
    eval "$(steps lora-base "$BASE_FILE")"
    log "LoRA base: $LORA_BASE (fallback=$LORA_FALLBACK) from $BASE_FILE"
    if [ -n "${LORA_USERS:-}" ]; then VALIDATE_USERS="$LORA_USERS"; log "LoRA base sets U = $LORA_USERS"; fi
    if [ "$LORA_BASE" = none ]; then log "no base served LoRA in the preflight: validation skipped"; exit 0; fi
    if [ "${VALIDATE_IF_FALLBACK:-0}" = 1 ] && [ "$LORA_FALLBACK" = 0 ]; then
      log "FP8 serves LoRA: no extra no-LoRA baseline needed (#4e reused)"; finish_step; exit 0
    fi
  else
    BASE_FILE=""
    if [ "${VALIDATE_IF_FALLBACK:-0}" = 1 ]; then log "no LoRA preflight verdict: baseline skipped"; exit 0; fi
    log "WARNING: no LoRA preflight verdict (plan $LORA_BASE_FROM, id $SESSION_ID): LoRA base = the config's own (FP8)"
  fi
fi
load_env
engine_python
validate_source
steps validate --capacity-json "$SRC/$BEST/capacity.json" \
  --experiment "$SRC/configs/$BEST.yaml" --out "$SESSION_DIR/configs/validation.yaml" \
  ${VALIDATION_MEASURE_S:+--measure-s "$VALIDATION_MEASURE_S"} ${VALIDATION_MAX_U:+--max-users "$VALIDATION_MAX_U"} \
  ${VALIDATE_USERS:+--users "$VALIDATE_USERS"} ${VALIDATE_ENGINE_ARGS:+--engine-args "$VALIDATE_ENGINE_ARGS"} \
  ${VALIDATE_LORA:+--lora "$VALIDATE_LORA" --lora-root "$LORA_ROOT"} ${BASE_FILE:+--base "$BASE_FILE"}
cli run "$SESSION_DIR/configs/validation.yaml" --run-dir "$SESSION_DIR/validate"
finish_step

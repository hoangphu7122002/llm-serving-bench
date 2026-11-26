#!/usr/bin/env bash
# lora-preflight — does the FP8 winner serve LoRA at all? If not, which bf16 base does? (~3 min, ≤ ~10 on fallback)
# Run alone:  PLAN=lora-preflight SESSION_DIR=results/runs/x_session<N>_lora-preflight bash scripts/ops/steps/lora-preflight.sh
# Inputs:   VALIDATE_FROM's capacity-best config + VALIDATE_ENGINE_ARGS (the exact validation engine) ·
#           LORA_PREFLIGHT='{"rank": 16, "n": 4}' (adapters loaded; made by the loras step) ·
#           VALIDATE_ENGINE=vllm-default (+ its VALIDATE_ENGINE_ARGS): the vLLM preflight, as in validate.sh (vLLM venv, its
#           flags only; the adapters are served with --lora-modules and asked as the request's `model`) ·
#           LORA_PREFLIGHT_READY_S = engine start timeout (default 600; vLLM's cold start with LoRA ~10 min: 1500) ·
#           LORA_BASES = ordered JSON of bases to try, e.g. {"fp8": {}, "bf16": {"_model": "qwen3-4b"}, …}
#           (`_model` swaps the weights, other keys are engine flags, null drops one).
# Outputs:  $SESSION_DIR/lora-base.json {base, fallback, overrides, tried: {<base>: {ok, ready_s, answers | error}}}
#           · lora-preflight/<base>.server.log
# Read it:  each base in order: engine start + one request to the base + one per adapter (lora_path a0 … a3); the
#           first that answers all wins. base = the first entry → FP8 + LoRA works; fallback: true → every LoRA plan
#           of this session (LORA_BASE_FROM=lora-preflight) runs on that base instead, and this plan's validate step
#           measures the same base without LoRA (the fair baseline). base: null → the LoRA plans skip their runs.
#           Never fails the plan. Dry run: the fake engine (every base answers → FP8).
source "$(dirname "$0")/_lib.sh"; begin lora-preflight
if ! steps time-left --step lora-preflight; then log "LoRA preflight skipped (time)"; exit 0; fi
load_env
ENGINE_KIND=sglang
[ -n "${VALIDATE_ENGINE:-}" ] && ENGINE_KIND="$(steps engine-kind "$VALIDATE_ENGINE")"
engine_python "$ENGINE_KIND"
validate_source
ENGINE_FLAG=""
[ -n "${VALIDATE_ENGINE:-}" ] && [ "$DRY" != 1 ] && ENGINE_FLAG="$VALIDATE_ENGINE"  # a dry run keeps the fake engine
steps lora-preflight --experiment "$SRC/configs/$BEST.yaml" ${VALIDATE_ENGINE_ARGS:+--engine-args "$VALIDATE_ENGINE_ARGS"} \
  ${ENGINE_FLAG:+--engine "$ENGINE_FLAG"} --lora-kind "$ENGINE_KIND" ${LORA_PREFLIGHT_READY_S:+--ready-timeout-s "$LORA_PREFLIGHT_READY_S"} \
  --lora "$LORA_PREFLIGHT" --lora-root "$LORA_ROOT" --bases "$LORA_BASES" --out "$SESSION_DIR"
finish_step

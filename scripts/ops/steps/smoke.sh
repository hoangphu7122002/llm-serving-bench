#!/usr/bin/env bash
# smoke — does the engine start and answer at all, and how fast is ONE request alone? (plan trtllm-l4-screen, note 22)
# Run alone:  PLAN=trtllm-l4-screen SESSION_DIR=results/runs/x_session<N>_<plan> bash scripts/ops/steps/smoke.sh   (GPU: ~5–20 min)
# Inputs:   VALIDATE_ENGINE (preset, e.g. trtllm-default) + VALIDATE_ENGINE_ARGS (JSON flags), SMOKE_MODELS (comma-separated
#           configs/models.yaml keys, tried in order: qwen3-4b-fp8,qwen3-4b = FP8 first, bf16 fallback), SMOKE_READY_S,
#           SMOKE_MAX_TPOT_S (optional gate, plan trtllm-l40s: single-stream TPOT above it = ok false, `gate` says why).
# Outputs:  $SESSION_DIR/smoke.json {ok, model, fallback, overrides, tried: {<model>: {ready_s, chat, ttft_s, tpot_s,
#           out_tokens, cached_tok, status | error}}} · smoke/<model>.server.log (+ .trtllm-options.yaml)
# Read it:  ok false = no model started, or the TPOT gate fired → the validate step skips itself (no cold start for nothing).
#           fallback true = FP8 did not start, the validate step runs on `model` (bf16 weights) and says so.
#           tpot_s = best-case decode speed alone; out_tokens != 256 = ignore_eos / min_tokens not honoured.
#           Dry run: skipped (plan dry_skip; the fake engine has nothing to smoke).
source "$(dirname "$0")/_lib.sh"; begin smoke
: "${VALIDATE_ENGINE:?smoke needs VALIDATE_ENGINE (an engine preset)}"
engine_python "$(steps engine-kind "$VALIDATE_ENGINE")"
steps smoke --engine "$VALIDATE_ENGINE" ${VALIDATE_ENGINE_ARGS:+--engine-args "$VALIDATE_ENGINE_ARGS"} \
  --models "${SMOKE_MODELS:-qwen3-4b-fp8}" --out "$SESSION_DIR" --ready-timeout-s "${SMOKE_READY_S:-1200}" \
  ${SMOKE_MAX_TPOT_S:+--max-tpot-s "$SMOKE_MAX_TPOT_S"}
steps smoke-ok "$SESSION_DIR/smoke.json" || { log "smoke: no model answered or the TPOT gate fired (see smoke.json)"; exit 1; }
finish_step

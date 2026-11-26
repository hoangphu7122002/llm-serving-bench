#!/usr/bin/env bash
# pd-vllm-matrix — which vLLM KV transfer variant works between the two L4 of one container, and how well (note 19).
# Run alone:  PLAN=pd-debug-vllm SESSION_DIR=results/runs/x_session17b_pd-debug-vllm bash scripts/ops/steps/pd-vllm-matrix.sh
#             (GPU: 2 x L4, ~30-40 min for the plan's 9 variants)
# Inputs:   VALIDATE_FROM's capacity-best config (the model) · VALIDATE_ENGINE=vllm-default + VALIDATE_ENGINE_ARGS (both
#           engines' shared flags; the plan adds enforce-eager for a faster start) · VALIDATE_REPLICAS = the base pd spec
#           (pd_protocol vllm) · PD_MATRIX_VARIANTS = ordered JSON {name: overrides} (kv_connector, engine_env, kv_extra,
#           kv_load_failure_policy, kv_buffer_device, engine_args) · PD_MATRIX_STAGES (optional JSON) ·
#           PD_MATRIX_READY_S (engine start timeout, default 600) · SESSION_DEADLINE (variants that no longer fit: "not run").
# Outputs:  $SESSION_DIR/pd-matrix/{probe.json, verdict.md, verdict.json, <variant>/{result.json, replica*.server.log,
#           router.server.log, requests.router.jsonl, requests.<stage>.jsonl, metrics<i>.txt}}
# Read it:  verdict.md: one row per variant (works · degrades · broken · no kv path · no start · not run), ok/n per stage,
#           TTFT p50 at concurrency 16, KV GB/s (NIXL metrics), expired leases, the first error. probe.json: is there PCIe P2P
#           (peer access, cuda IPC) inside the container at all. What each row proves and what to do next: docs/notes/19.
#           Never fails the plan (a broken variant is a result). Dry run: the fake engine plays vLLM's PD protocol.
source "$(dirname "$0")/_lib.sh"; begin pd-vllm-matrix
load_env
ENGINE_KIND=vllm
[ -n "${VALIDATE_ENGINE:-}" ] && ENGINE_KIND="$(steps engine-kind "$VALIDATE_ENGINE")"
engine_python "$ENGINE_KIND"
validate_source
ENGINE_FLAG=""
if [ -n "${VALIDATE_ENGINE:-}" ]; then
  if [ "$DRY" = 1 ]; then log "DRY: the fake engine stands in for $VALIDATE_ENGINE"; else ENGINE_FLAG="$VALIDATE_ENGINE"; fi
fi
DRY_FLAG=""; [ "$DRY" = 1 ] && DRY_FLAG="--dry"
cli pd_vllm_matrix --experiment "$SRC/configs/$BEST.yaml" ${ENGINE_FLAG:+--engine "$ENGINE_FLAG"} \
  ${VALIDATE_ENGINE_ARGS:+--engine-args "$VALIDATE_ENGINE_ARGS"} --replicas "$VALIDATE_REPLICAS" \
  --variants "$PD_MATRIX_VARIANTS" ${PD_MATRIX_STAGES:+--stages "$PD_MATRIX_STAGES"} \
  ${PD_MATRIX_READY_S:+--ready-timeout-s "$PD_MATRIX_READY_S"} --margin-s "${PLAN_MARGIN_S:-300}" \
  --out "$SESSION_DIR/pd-matrix" $DRY_FLAG
finish_step

#!/usr/bin/env bash
# dynamo-matrix — the validate step once per Dynamo variant, same levels, same seed, one container (plan dynamo-a100,
# runbook docs/ops/plans/dynamo-a100.md). GPU: ~25 min per variant (engine start + levels).
# Run alone:  PLAN=dynamo-a100 SESSION_DIR=results/runs/x_session31a_dynamo-a100 bash scripts/ops/steps/dynamo-matrix.sh
# Inputs:   DYNAMO_VARIANTS='[{"name": "agg-kv", "args": {"layout": "agg", "router": "kv"}}, …]' (run order; each `args` merged
#           over VALIDATE_ENGINE_ARGS = the dynamo-vllm preset's launcher flags) + every validate param (VALIDATE_FROM, VALIDATE_ENGINE,
#           VALIDATE_MODEL, VALIDATE_USERS, VALIDATE_WORKERS, VALIDATION_MEASURE_S …): see validate.sh. A variant may also
#           name a "model" (configs/models.yaml key): VALIDATE_MODEL for that variant only (plan l40s-box-kv-dtype).
# Outputs:  per variant $SESSION_DIR/validate-<name>/ (levels/U=<n>.json with window_epoch, summary.parquet, server.log = the launcher's
#           prefixed log, dynamo-metrics.jsonl = /metrics of the frontend and both workers every 5 s) + configs/validate-<name>.yaml.
# Read it:  scripts/analysis/dynamo_compare.py $SESSION_DIR (the dynamo-report step) = attainment per variant and U, and per level the
#           queue wait / prefill time / NIXL transfer time per worker, separately. A variant with summary.parquet is skipped on a
#           resume; a variant that fails (engine did not start: e.g. NIXL under gVisor, note 19) is logged and the next one runs.
#           topo.json without NVLink → nothing runs (exit 1). Dry run: the fake engine stands in for every variant.
#           A variant may carry `"replicas": {...}` (plan l40s-box-routing, 43b: the arms differ by router only), merged
#           over VALIDATE_REPLICAS and exported for that variant. `"router": "sglang"` (SGLang's sglang_router) needs the
#           package in the SGLang venv: without it (and always in a dry run) the arm is skipped with a log line, not
#           counted as missing.
source "$(dirname "$0")/_lib.sh"; begin dynamo-matrix
if [ -f "$SESSION_DIR/topo.json" ] && ! steps topo-ok "$SESSION_DIR/topo.json"; then
  log "no NVLink (topo.json): no variant runs"; exit 1
fi
: "${DYNAMO_VARIANTS:?dynamo-matrix needs DYNAMO_VARIANTS (JSON list of {name, args})}"
VARIANTS="$(steps matrix-variants "$DYNAMO_VARIANTS" --base-args "${VALIDATE_ENGINE_ARGS:-}" \
  --base-replicas "${VALIDATE_REPLICAS:-}")"
BASE_REPLICAS="${VALIDATE_REPLICAS:-}"
sglang_router_ok() {  # SGLang's own router importable from the SGLang venv (never in a dry run: no fake of it)
  [ "$DRY" = 1 ] && return 1
  engine_python sglang
  "$ENGINE_PYTHON" -c "import sglang_router" >/dev/null 2>&1
}
gpus_free() {  # wait until the run's GPUs show < 1 GiB used (the previous variant's workers are gone), at most 120 s
  [ "$DRY" = 1 ] && return 0
  # only the run's GPUs (nvidia-smi ignores CUDA_VISIBLE_DEVICES): on the shared box law-rag keeps GPU 1 busy
  for _ in $(seq 60); do
    used="$(nvidia-smi ${CUDA_VISIBLE_DEVICES:+-i "$CUDA_VISIBLE_DEVICES"} --query-gpu=memory.used \
      --format=csv,noheader,nounits 2>/dev/null | sort -n | tail -1)"
    [ -n "$used" ] && [ "$used" -lt 1024 ] && return 0
    sleep 2
  done
  log "WARNING: a GPU still shows ${used:-?} MiB used before the next variant"
}
missing=""
while IFS=$'\t' read -r name args model reps; do
  [ -n "$name" ] || continue
  [ "$model" = "-" ] && model=""  # matrix-variants holds an empty model's place with "-" when replicas follow
  if [ -f "$SESSION_DIR/validate-$name/summary.parquet" ]; then log "variant $name: done before, skipped"; continue; fi
  case "$reps" in *'"router": "sglang"'*)
    if ! sglang_router_ok; then log "variant $name: sglang_router not installed (or dry run): arm skipped"; continue; fi ;;
  esac
  log "variant $name: $args${model:+ model=$model}${reps:+ replicas $reps}"
  mkdir -p "$SESSION_DIR/validate-$name"
  # a variant's own "model" (plan l40s-box-kv-dtype: the bf16 checkpoint) replaces VALIDATE_MODEL for that variant only
  DYNAMO_METRICS_OUT="$SESSION_DIR/validate-$name/dynamo-metrics.jsonl" VALIDATE_DIR="validate-$name" \
    VALIDATE_MODEL="${model:-${VALIDATE_MODEL:-}}" \
    VALIDATE_ENGINE_ARGS="$args" VALIDATE_REPLICAS="${reps:-$BASE_REPLICAS}" FORCE=1 \
    bash scripts/ops/steps/validate.sh </dev/null || log "WARNING: variant $name failed (the next one runs)"
  # </dev/null: TensorRT-LLM (mpirun) read the rest of $VARIANTS from stdin, so 41a/41b ran only the first arm
  cleanup_engines
  gpus_free
  [ -f "$SESSION_DIR/validate-$name/summary.parquet" ] || missing="$missing $name"
done <<<"$VARIANTS"
rm -f "$SESSION_DIR/.done/validate"  # validate.sh marked itself done per variant; this step's own marker is what counts
[ -z "$missing" ] || { log "variants without a result:$missing"; exit 1; }
finish_step

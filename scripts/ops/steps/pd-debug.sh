#!/usr/bin/env bash
# pd-debug — the PD debug matrix (plans pd-debug / pd-debug-nixl, docs/notes/18): one prefill (GPU0) + decode (GPU1)
#   pair per variant, behind the router (policy pd), probed, stopped, cleaned up; which KV-transfer setting survives load?
# Run alone:  PLAN=pd-debug SESSION_DIR=results/runs/x_session16b_pd-debug bash scripts/ops/steps/pd-debug.sh   (GPU: ~4 min / variant)
# Inputs:   VALIDATE_FROM's capacity-best config + best.env + VALIDATE_ENGINE_ARGS (the validated engine, as validate.sh) ·
#           PD_DEBUG = JSON {replicas, engine_args, probe, variants, sysctl} (measure/domain/pd_debug.py).
# Outputs:  $SESSION_DIR/pd-debug/<variant>/{replica0-prefill,replica1-decode,router}.server.log, requests.jsonl, result.json ·
#           $SESSION_DIR/pd-debug/summary.{md,json}
# Read it:  summary.md: one row per variant (verdict OK / FAILS at <phase> / SEQUENTIAL FAILS / NO START / SKIPPED), then
#           the first failure line of each engine log with the lines before it. How to act on it: docs/notes/18 §4.
#           A failed variant never stops the matrix; variants that no longer fit before SESSION_DEADLINE are skipped
#           (a rerun with the same SESSION_ID resumes: finished variants are kept). Dry run: fake engine, --quick probes.
source "$(dirname "$0")/_lib.sh"; begin pd-debug
if ! steps time-left --step pd-debug; then log "pd-debug skipped (time)"; exit 0; fi
load_env
engine_python sglang
validate_source
QUICK=""
[ "$DRY" = 1 ] && QUICK=--quick
cleanup_engines  # nothing of an earlier step may hold a GPU
cli pd_debug --experiment "$SRC/configs/$BEST.yaml" ${VALIDATE_ENGINE_ARGS:+--engine-args "$VALIDATE_ENGINE_ARGS"} \
  --spec "$PD_DEBUG" --out "$SESSION_DIR/pd-debug" --margin-s "${PLAN_MARGIN_S:-300}" $QUICK
cleanup_engines
finish_step

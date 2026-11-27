#!/usr/bin/env bash
# arm-report — the comparison page of a dynamo-matrix run whose arms differ only in engine args (plans l40s-box-*
# sessions 41*; CPU, seconds): scripts/analysis/arm_compare.py over every validate-<arm>/ of the session.
# Run alone:  PLAN=l40s-box-trtllm-tail-a SESSION_DIR=results/runs/x_session41a_l40s-box-trtllm-tail-a bash scripts/ops/steps/arm-report.sh
# Inputs:   DYNAMO_VARIANTS (the arms' run order; the first is the base of the Δ column), validate-<arm>/{levels, server.log}.
# Outputs:  report/arm-compare.md: KV pool per arm; attainment, prefix hit per arm and U (mean ± sd over seeds);
#           TPOT p50 / p90 and the share of requests with TPOT > 50 ms, overall and per prompt-length bin.
# Read it:  see the script's docstring. Always runs (a final step, no .done skip), also when an arm produced nothing.
source "$(dirname "$0")/_lib.sh"
STEP_NAME=arm-report; log "start arm-report"
ARMS=""
[ -n "${DYNAMO_VARIANTS:-}" ] && ARMS="$(steps matrix-variants "$DYNAMO_VARIANTS" --base-args '{}' | cut -f1 | paste -sd, -)"
"${PYTHON_CMD[@]}" scripts/analysis/arm_compare.py "$SESSION_DIR" --arms "$ARMS" --out "$SESSION_DIR/report/arm-compare.md" \
  >/dev/null || { log "WARNING: arm-report failed"; exit 1; }
finish_step

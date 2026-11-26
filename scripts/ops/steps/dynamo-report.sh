#!/usr/bin/env bash
# dynamo-report — the comparison page of plan dynamo-a100 (CPU, seconds): scripts/analysis/dynamo_compare.py over every
# validate-<variant>/ of the session. Runbook docs/ops/plans/dynamo-a100.md.
# Run alone:  PLAN=dynamo-a100 SESSION_DIR=results/runs/x_session31a_dynamo-a100 bash scripts/ops/steps/dynamo-report.sh
# Outputs:  report/dynamo-compare.md (attainment per variant and U; queue wait / prefill / NIXL transfer per worker per level)
# Read it:  see the script's docstring. Always runs (a final step, no .done skip), also when no variant produced a level.
source "$(dirname "$0")/_lib.sh"
STEP_NAME=dynamo-report; log "start dynamo-report"
"${PYTHON_CMD[@]}" scripts/analysis/dynamo_compare.py "$SESSION_DIR" --out "$SESSION_DIR/report/dynamo-compare.md" \
  || { log "WARNING: dynamo-report failed"; exit 1; }
finish_step

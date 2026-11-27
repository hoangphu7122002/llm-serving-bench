#!/usr/bin/env bash
# routing-report — the comparison page of plan l40s-box-routing (43b, CPU, seconds): scripts/analysis/routing_compare.py
# over every validate-<arm>/ of the session.
# Run alone:  PLAN=l40s-box-routing SESSION_DIR=results/runs/x_session43b_l40s-box-routing bash scripts/ops/steps/routing-report.sh
# Outputs:  report/routing-compare.md (attainment per arm and U; per replica share / prefix hit / TTFT / standard / queue
#           depth and wait; balance vs reuse per arm)
# Read it:  see the script's docstring. Always runs (a final step, no .done skip), also when no arm produced a level.
source "$(dirname "$0")/_lib.sh"
STEP_NAME=routing-report; log "start routing-report"
PYTHONPATH=src "${PYTHON_CMD[@]}" scripts/analysis/routing_compare.py "$SESSION_DIR" \
  --out "$SESSION_DIR/report/routing-compare.md" >/dev/null || { log "WARNING: routing-report failed"; exit 1; }
finish_step

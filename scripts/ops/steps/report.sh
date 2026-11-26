#!/usr/bin/env bash
# report — one page for the run and the load-test answer checks (CPU, seconds).
# Run alone:  PLAN=quant-cache SESSION_DIR=results/runs/x_session<N>_<plan> bash scripts/ops/steps/report.sh
# Inputs:   whatever the earlier steps left (missing steps show "not run").
# Outputs:  report/{report.md, fig_probe.png, answers.md, answers.json}
# Read it:  report.md first (preflight, quality gate, probe, winner, capacity, validation, cache runs); answers.md =
#           validity / repetition / agreement with the bf16 probe variant ($ANSWERS_REFERENCE) / canary per config ×
#           level × class. Always runs (no .done skip): a final step of the plan, before push.
source "$(dirname "$0")/_lib.sh"
STEP_NAME=report; log "start report"
RC=0
cli report "$SESSION_DIR" >/dev/null || { log "WARNING: report failed"; RC=1; }
if [ -n "$(find "$SESSION_DIR" -name '*.answers.parquet' -print -quit)" ]; then
  cli answers "$SESSION_DIR" --reference "$ANSWERS_REFERENCE" >/dev/null || { log "WARNING: answers failed"; RC=1; }
else log "no load-test answers to check"; fi
[ "$RC" -eq 0 ] || exit "$RC"
finish_step

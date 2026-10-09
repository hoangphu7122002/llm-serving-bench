#!/usr/bin/env bash
# 08 report + push — one page for the session, the load-test answer checks, heavy files to the HF runs repo.
# Run alone:  SESSION_DIR=results/session4/x bash scripts/session4/08_report.sh   (CPU: ~2–5 min, mostly the upload)
# Inputs:   whatever the earlier steps left (missing steps show "not run").
# Outputs:  report/{report.md, fig_probe.png, answers.md, answers.json} · HF.txt (pointer to the HF runs repo)
# Read it:  report.md first (preflight, quality gate, probe, winner, capacity, validation, cache runs); answers.md =
#           validity / repetition / agreement with the bf16 probe variant / canary per config × level × class.
#           push-run uploads the WHOLE session (answers, canary, level parquets, logs, quality raw files) to
#           hoangphu7122002ai/llm-serving-bench-runs:session4/<id>; skipped in a dry run. Always runs (no .done skip),
#           before the watcher copies back and stops the Studio.
source "$(dirname "$0")/_lib.sh"
STEP_NAME=08_report; log "start 08_report"
RC=0
cli report "$SESSION_DIR" >/dev/null || { log "WARNING: report failed"; RC=1; }
if [ -n "$(find "$SESSION_DIR" -name '*.answers.parquet' -print -quit)" ]; then
  cli answers "$SESSION_DIR" --reference "$ANSWERS_REFERENCE" >/dev/null || { log "WARNING: answers failed"; RC=1; }
else log "no load-test answers to check"; fi
if [ "$DRY" = "1" ]; then log "DRY: no push to the HF runs repo"
else
  "${PYTHON_CMD[@]}" scripts/data_hub.py push-run --session "$SESSION_DIR" || { log "WARNING: push-run failed"; RC=1; }
fi
[ "$RC" -eq 0 ] || exit "$RC"
finish_step

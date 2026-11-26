#!/usr/bin/env bash
# push — heavy files of the run to the HF runs repo (CPU: ~2–5 min, mostly the upload).
# Run alone:  PLAN=quant-cache SESSION_DIR=results/runs/x_session<N>_<plan> bash scripts/ops/steps/push.sh
# Inputs:   the whole $SESSION_DIR; HF token in the environment (.env).
# Outputs:  HF.txt (pointer to the HF runs repo)
# Read it:  push-run uploads the WHOLE run (answers, canary, level parquets, logs, quality raw files) to
#           hoangphu7122002ai/llm-serving-bench-runs:runs/<id>_session<N>_<plan>; skipped in a dry run. Always runs (no .done
#           skip), last, before the vendor copies the light files back and stops the machine. run_plan.sh also
#           pushes in the background after every earlier step (PUSH_EVERY_STEP); this final push completes it.
source "$(dirname "$0")/_lib.sh"
STEP_NAME=push; log "start push"
if [ "$DRY" = "1" ]; then log "DRY: no push to the HF runs repo"
else
  "${PYTHON_CMD[@]}" scripts/data/data_hub.py push-run --session "$SESSION_DIR" || { log "WARNING: push-run failed"; exit 1; }
fi
finish_step

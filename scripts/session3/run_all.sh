#!/usr/bin/env bash
# GPU session 3 — all steps in order, on the Studio (normally started by scripts/vendors/lightning/gpu_session_watch.py in tmux).
#   bash scripts/session3/run_all.sh                 real session (one L4 start; the watcher enforces the 2 h 15 cap)
#   DRY=1 PROBE_EXP=… BASE_EXP=… BEST_TEMPLATE=… bash scripts/session3/run_all.sh    fake engine; skips 01 (needs the GPU box)
# Steps: 01 record · 02 probe · 03 winner · 04 quality · 05 capacity · 06 validate (each also runs alone, see its header).
# Outputs: $SESSION_DIR (results/session3/$SESSION_ID); log ~/session3.log (SESSION_LOG); marker DONE or FAILED.
# Re-running with the same SESSION_ID resumes: finished steps are skipped, interrupted ones resume their levels.
source "$(dirname "$0")/_lib.sh"
SESSION_LOG="${SESSION_LOG:-$HOME/session3.log}"
rm -f "$SESSION_DIR/DONE" "$SESSION_DIR/FAILED"
exec > >(tee -a "$SESSION_LOG") 2>&1
STEP=start
trap 'c=$?; if [ $c -eq 0 ] && [ "$STEP" = done ]; then touch "$SESSION_DIR/DONE"; log DONE; else echo "step=$STEP exit=$c" >"$SESSION_DIR/FAILED"; log "FAILED at $STEP (exit $c)"; fi' EXIT
trap 'exit 130' INT TERM
export SESSION_DIR
for s in 01_record 02_probe 03_winner 04_quality 05_capacity 06_validate; do
  if [ "$DRY" = 1 ] && [[ "$s" =~ ^01 ]]; then log "DRY: skip $s"; continue; fi
  STEP=$s; bash "scripts/session3/$s.sh"
done
STEP=done

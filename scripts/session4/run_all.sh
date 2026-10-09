#!/usr/bin/env bash
# GPU session 4 — all steps in order, on the Studio (normally started by scripts/vendors/lightning/gpu_session_watch.py
# --session 4, in tmux). Question: how many users do FP8 / INT4 and KV reuse (prefix cache, HiCache) add on one L4?
#   bash scripts/session4/run_all.sh                 real session (one L4 start; the watcher enforces the 5 h 30 cap)
#   DRY=1 SESSION_EXP=… PROBE_EXP=… … bash scripts/session4/run_all.sh   fake engine (session4_steps.write_dry_configs)
# Steps: 01 preflight · 02 quality · 03 probe · 04 winner · 05 capacity · 06 validate · 07 cache · 08 report + push.
# A failed step NEVER ends the session: it is logged in $SESSION_DIR/steps.txt and the next step runs (each step
# reads what the earlier ones left and falls back). With SESSION_DEADLINE (epoch s) every GPU step is also bounded
# by `timeout` to end ≥ 10 min before it, so 08 (report + push) always runs before the watcher stops the Studio.
# Outputs: $SESSION_DIR (results/session4/$SESSION_ID); log ~/session4.log (SESSION_LOG); marker DONE (end reached)
# or FAILED (the driver itself died). Re-running with the same SESSION_ID resumes (finished steps are skipped).
source "$(dirname "$0")/_lib.sh"
SESSION_LOG="${SESSION_LOG:-$HOME/session4.log}"
STEP_MARGIN_S="${STEP_MARGIN_S:-600}"   # keep 10 min for 08 report + push + copy back
rm -f "$SESSION_DIR/DONE" "$SESSION_DIR/FAILED"
exec > >(tee -a "$SESSION_LOG") 2>&1
STEP=start
trap 'c=$?; if [ $c -eq 0 ] && [ "$STEP" = done ]; then touch "$SESSION_DIR/DONE"; log DONE; else echo "step=$STEP exit=$c" >"$SESSION_DIR/FAILED"; log "FAILED at $STEP (exit $c)"; fi' EXIT
trap 'exit 130' INT TERM
export SESSION_DIR
TIMEOUT="$(command -v timeout || true)"
for s in 01_preflight 02_quality 03_probe 04_winner 05_capacity 06_validate 07_cache 08_report; do
  STEP=$s; t0=$(date +%s); rc=0
  if [ -n "${SESSION_DEADLINE:-}" ] && [ "$s" != 08_report ]; then
    left=$(( ${SESSION_DEADLINE%.*} - t0 - STEP_MARGIN_S ))
    if [ "$left" -le 0 ]; then
      log "$s skipped: deadline reached"; echo "$s skipped (deadline) 0 s" >>"$SESSION_DIR/steps.txt"; continue
    fi
    if [ -n "$TIMEOUT" ]; then "$TIMEOUT" -k 30 "$left" bash "scripts/session4/$s.sh" || rc=$?
    else bash "scripts/session4/$s.sh" || rc=$?; fi
  else
    bash "scripts/session4/$s.sh" || rc=$?
  fi
  cleanup_engines
  if [ "$rc" -eq 124 ]; then st="killed at its time bound"
  elif [ "$rc" -ne 0 ]; then st="failed (exit $rc)"
  elif [ -e "$SESSION_DIR/.done/$s" ]; then st=ok
  else st="skipped (time)"; fi
  [ "$st" = ok ] || log "WARNING: $s $st — the session goes on"
  echo "$s $st $(( $(date +%s) - t0 )) s" >>"$SESSION_DIR/steps.txt"
done
STEP=done

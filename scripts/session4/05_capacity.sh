#!/usr/bin/env bash
# 05 capacity — how many concurrent requests C (and users U, Little's law) does the winner hold per SLO tier?
# Run alone:  SESSION_DIR=results/session4/x bash scripts/session4/05_capacity.sh   (GPU: ~45 min)
# Inputs:   configs/capacity-best.yaml + best.env (step 04). The bf16 baseline is known from session 3 (not re-run).
# Outputs:  $SESSION_DIR/capacity-best/{capacity.json, summary.parquet, levels/, server.log, …}
# Read it:  capacity.json per tier: c_max, r_mean_s, users_mean_z = C·(R + Z̄)/R. Compare with session 3:
#           standard C 3 / ~214 users (flashinfer-mixed bf16). Resumable per level; skipped (not done) when
#           SESSION_DEADLINE leaves < ~45 min + margin.
source "$(dirname "$0")/_lib.sh"; begin 05_capacity
if ! steps4 time-left --step capacity; then log "capacity skipped (time)"; exit 0; fi
load_env
engine_python
cli capacity "$SESSION_DIR/configs/capacity-best.yaml" --run-dir "$SESSION_DIR/capacity-best"
cat "$SESSION_DIR/capacity-best/capacity.json"
finish_step

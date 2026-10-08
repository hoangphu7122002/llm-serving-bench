#!/usr/bin/env bash
# 02 probe — which engine variant serves the most concurrent requests inside the SLO on the real request mix?
# Run alone:  SESSION_DIR=results/session3/x bash scripts/session3/02_probe.sh        (GPU: ~40 min for 9 variants)
# Inputs:   $PROBE_EXP (default config/experiments/g3-probe-backends.yaml): variants × concurrency, Z = 0.
# Outputs:  $SESSION_DIR/probe/{probe.parquet, probe.json, <variant>.server.log, command.txt, metadata.json}
# Read it:  one row per variant × C with TTFT / TPOT p50 + p90, inter-token stalls, throughput. Written after every
#           level, so a restart resumes where it stopped. Step 03 turns it into a winner.
source "$(dirname "$0")/_lib.sh"; begin 02_probe
engine_python
cli probe "$PROBE_EXP" --run-dir "$SESSION_DIR/probe"
finish_step

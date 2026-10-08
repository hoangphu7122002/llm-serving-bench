#!/usr/bin/env bash
# 03 winner — which variant wins, and what configs do the next steps run? (CPU only, seconds)
# Run alone:  SESSION_DIR=results/session3/x bash scripts/session3/03_winner.sh   (needs $SESSION_DIR/probe/probe.parquet)
# Inputs:   probe/probe.parquet, $PROBE_EXP (variant definitions), $BEST_TEMPLATE (capacity template).
# Outputs:  probe/winner.json (variant, flags, score, reason, ranking) ·
#           configs/{capacity-best.yaml, capacity-best-fp8.yaml, f7.json, best.env}
# Read it:  winner.json "reason" says why it won (rule: largest C where p90 TTFT ≤ 1 s and p90 TPOT ≤ 50 ms, ties →
#           fewer flags → lower TPOT). capacity-best*.yaml = the winner's flags (+ FP8 weights + FP8 KV for -fp8);
#           best.env = the winner's per-variant env vars.
source "$(dirname "$0")/_lib.sh"; begin 03_winner
[ -f "$SESSION_DIR/probe/probe.parquet" ] || { echo "no probe.parquet: run 02_probe first"; exit 1; }
cli winner "$SESSION_DIR/probe"
steps configs --winner "$SESSION_DIR/probe/winner.json" --probe-exp "$PROBE_EXP" \
  --template "$BEST_TEMPLATE" --out "$SESSION_DIR/configs"
finish_step

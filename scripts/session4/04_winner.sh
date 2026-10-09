#!/usr/bin/env bash
# 04 winner — the best variant among those whose quantization passed the quality gate (CPU, seconds).
# Run alone:  SESSION_DIR=results/session4/x bash scripts/session4/04_winner.sh   (needs probe/probe.parquet)
# Inputs:   probe/probe.parquet, configs/probe.yaml, quality_gate.json (missing → only bf16-weight variants),
#           $BEST_TEMPLATE (config/experiments/g4-capacity-best.yaml).
# Outputs:  probe/winner.json (variant, score, reason, ranking, only = the variants allowed to win) ·
#           configs/{capacity-best.yaml, best.env}
# Read it:  variant → quality label by weights + KV dtype (fp8 → fp8, int4-kvfp8-* → int4-kvfp8, bf16 → reference);
#           check variants (bf16-t07) never win. No probe at all → $FALLBACK_VARIANT (logged in winner.json reason).
source "$(dirname "$0")/_lib.sh"; begin 04_winner
PROBE_CFG="$SESSION_DIR/configs/probe.yaml"
[ -f "$PROBE_CFG" ] || PROBE_CFG="$PROBE_EXP"
ALLOWED="$(steps4 allowed --probe-exp "$PROBE_CFG" --session-exp "$SESSION_EXP" --gate "$SESSION_DIR/quality_gate.json")"
log "variants allowed to win (quality gate): ${ALLOWED:-none}"
mkdir -p "$SESSION_DIR/probe"
if [ -f "$SESSION_DIR/probe/probe.parquet" ] && cli winner "$SESSION_DIR/probe" --only "$ALLOWED"; then :
else
  log "WARNING: no probe winner; falling back to $FALLBACK_VARIANT"
  printf '{"variant": "%s", "score": 0, "engine_flags": [], "reason": "fallback: probe or winner failed", "ranking": []}\n' \
    "$FALLBACK_VARIANT" >"$SESSION_DIR/probe/winner.json"
fi
steps4 best-config --winner "$SESSION_DIR/probe/winner.json" --probe-exp "$PROBE_CFG" --template "$BEST_TEMPLATE" \
  --out "$SESSION_DIR/configs"
finish_step

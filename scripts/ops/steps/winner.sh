#!/usr/bin/env bash
# winner — which variant wins, and what configs do the next steps run? (CPU only, seconds)
# Run alone:  PLAN=<plan> SESSION_DIR=results/runs/x_session<N>_<plan> bash scripts/ops/steps/winner.sh   (needs probe/probe.parquet)
# Inputs:   probe/probe.parquet, the probe experiment (variant definitions), $BEST_TEMPLATE (capacity template).
#           Plan param WINNER_MODE:
#             plain (backends)    every variant may win.
#             gated (quant-cache) only variants whose quantization passed quality_gate.json (missing → only
#                                 bf16-weight variants); configs/probe.yaml is the probe experiment.
# Outputs:  probe/winner.json (variant, flags, score, reason, ranking[, only]) ·
#           plain: configs/{capacity-best.yaml, capacity-best-fp8.yaml, f7.json, best.env}
#           gated: configs/{capacity-best.yaml, best.env}
# Read it:  winner.json "reason" says why it won (rule: largest C where p90 TTFT ≤ 1 s and p90 TPOT ≤ 50 ms, ties →
#           fewer flags → lower TPOT). plain: capacity-best*.yaml = the winner's flags (+ FP8 weights + FP8 KV for -fp8);
#           gated: variant → quality label by weights + KV dtype (fp8 → fp8, int4-kvfp8-* → int4-kvfp8, bf16 →
#           reference); check variants (bf16-t07) never win. No probe at all → $FALLBACK_VARIANT (in the reason).
#           best.env = the winner's per-variant env vars.
source "$(dirname "$0")/_lib.sh"; begin winner
case "$WINNER_MODE" in
plain)
  [ -f "$SESSION_DIR/probe/probe.parquet" ] || { echo "no probe.parquet: run step probe first"; exit 1; }
  cli winner "$SESSION_DIR/probe"
  steps configs --winner "$SESSION_DIR/probe/winner.json" --probe-exp "$PROBE_EXP" \
    --template "$BEST_TEMPLATE" --out "$SESSION_DIR/configs"
  ;;
gated)
  PROBE_CFG="$SESSION_DIR/configs/probe.yaml"
  [ -f "$PROBE_CFG" ] || PROBE_CFG="$PROBE_EXP"
  ALLOWED="$(steps allowed --probe-exp "$PROBE_CFG" --session-exp "$SESSION_EXP" --gate "$SESSION_DIR/quality_gate.json")"
  log "variants allowed to win (quality gate): ${ALLOWED:-none}"
  mkdir -p "$SESSION_DIR/probe"
  if [ -f "$SESSION_DIR/probe/probe.parquet" ] && cli winner "$SESSION_DIR/probe" --only "$ALLOWED"; then :
  else
    log "WARNING: no probe winner; falling back to $FALLBACK_VARIANT"
    printf '{"variant": "%s", "score": 0, "engine_flags": [], "reason": "fallback: probe or winner failed", "ranking": []}\n' \
      "$FALLBACK_VARIANT" >"$SESSION_DIR/probe/winner.json"
  fi
  steps best-config --winner "$SESSION_DIR/probe/winner.json" --probe-exp "$PROBE_CFG" --template "$BEST_TEMPLATE" \
    --out "$SESSION_DIR/configs"
  ;;
*) echo "unknown WINNER_MODE=$WINNER_MODE (plain|gated)"; exit 2 ;;
esac
finish_step

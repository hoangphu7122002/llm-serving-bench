#!/usr/bin/env bash
# 03 probe — which engine variant (bf16 / FP8 / INT4 × chunk 256 / max-running / fcfs) holds the most requests in flight?
# Run alone:  SESSION_DIR=results/session4/x bash scripts/session4/03_probe.sh      (GPU: ~10 min per variant, ~80 min)
# Inputs:   $PROBE_EXP (config/experiments/g4-probe.yaml), preflight.json (variants on failed weights dropped).
# Outputs:  configs/probe.yaml (the effective experiment) · $SESSION_DIR/probe/{probe.parquet, probe.json,
#           <variant>.server.log, levels/<variant>_C=<c>.{parquet,answers.parquet,canary.jsonl}, command.txt, …}
# Read it:  one row per variant × C (4/8/16/32; bf16-t07 only C = 8 at temperature 0.7: its TPOT must equal bf16's).
#           Resumable per level. A variant that would not fit before SESSION_DEADLINE − ${PROBE_RESERVE_MIN:-55} min is
#           not started (exit 3, step not done: a resume measures it).
source "$(dirname "$0")/_lib.sh"; begin 03_probe
engine_python
steps4 probe-config --probe-exp "$PROBE_EXP" --session-exp "$SESSION_EXP" --preflight "$SESSION_DIR/preflight.json" \
  --out "$SESSION_DIR/configs/probe.yaml"
DL="$(steps4 deadline --reserve-min "${PROBE_RESERVE_MIN:-55}")"
cli probe "$SESSION_DIR/configs/probe.yaml" --run-dir "$SESSION_DIR/probe" ${DL:+--deadline "$DL" --variant-min 10}
finish_step

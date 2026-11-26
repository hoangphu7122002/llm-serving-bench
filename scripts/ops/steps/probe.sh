#!/usr/bin/env bash
# probe — which engine variant serves the most concurrent requests inside the SLO on the real request mix?
# Run alone:  PLAN=<plan> SESSION_DIR=results/runs/x_session<N>_<plan> bash scripts/ops/steps/probe.sh      (GPU: ~40–80 min)
# Inputs:   $PROBE_EXP: variants × concurrency (REUSE_FROM: identical variants of earlier runs are copied,
#           see reuse.json). Plan param PROBE_MODE:
#             plain    (backends, g3-probe-v2: 9 variants, Z = 0, ~40 min) → run as is.
#             filtered (quant-cache, g4-probe: bf16 / FP8 / INT4 × chunk 256 / max-running / fcfs, ~10 min per variant)
#                      → configs/probe.yaml (the effective experiment: variants on failed weights dropped, from
#                      preflight.json). A variant that would not fit before SESSION_DEADLINE − ${PROBE_RESERVE_MIN:-55}
#                      min is not started (exit 3, step not done: a resume measures it).
#             embedding (one-l4-embed-capacity-*, note 29) → the embedding model ALONE: closed-loop ladder on
#                      /v1/embeddings, single (1 x 512 tokens, query) and batch (32 x 512, indexing); plan param
#                      PROBE_ENGINE = sglang (default) | vllm picks the venv; a level that would end after
#                      SESSION_DEADLINE − ${PROBE_RESERVE_MIN:-5} min is not started (exit 3).
#                      Outputs: embed.parquet, probe.json, embed-capacity.json, levels/<variant>_<mode>_C=<c>.parquet.
# Outputs:  $SESSION_DIR/probe/{probe.parquet, probe.json, <variant>.server.log, command.txt, metadata.json}
#           (filtered: + levels/<variant>_C=<c>.{parquet,answers.parquet,canary.jsonl})
# Read it:  one row per variant × C with TTFT / TPOT p50 + p90, inter-token stalls, throughput. Written after every
#           level, so a restart resumes where it stopped (filtered: bf16-t07 only C = 8 at temperature 0.7, its TPOT
#           must equal bf16's). Step winner turns it into a winner.
source "$(dirname "$0")/_lib.sh"; begin probe
engine_python "${PROBE_ENGINE:-sglang}"
case "$PROBE_MODE" in
plain)
  cli probe "$PROBE_EXP" --run-dir "$SESSION_DIR/probe"
  ;;
filtered)
  steps probe-config --probe-exp "$PROBE_EXP" --session-exp "$SESSION_EXP" --preflight "$SESSION_DIR/preflight.json" \
    --out "$SESSION_DIR/configs/probe.yaml"
  if [ -n "${REUSE_FROM:-}" ]; then  # identical variants measured earlier: their rows are copied, not re-run
    steps reuse probe --from "$REUSE_FROM" --exp "$SESSION_DIR/configs/probe.yaml" --session-dir "$SESSION_DIR" \
      || log "WARNING: reuse failed"
  fi
  DL="$(steps deadline --reserve-min "${PROBE_RESERVE_MIN:-55}")"
  cli probe "$SESSION_DIR/configs/probe.yaml" --run-dir "$SESSION_DIR/probe" ${DL:+--deadline "$DL" --variant-min 10}
  ;;
embedding)
  DL="$(steps deadline --reserve-min "${PROBE_RESERVE_MIN:-5}")"
  cli probe "$PROBE_EXP" --embedding --run-dir "$SESSION_DIR/probe" ${DL:+--deadline "$DL"}
  ;;
*) echo "unknown PROBE_MODE=$PROBE_MODE (plain|filtered|embedding)"; exit 2 ;;
esac
finish_step

#!/usr/bin/env bash
# side-channel — prefix-cache timing side channel (plan l40s-box-side-channel, 43a): victim secret, then a hit or
#   miss probe (max_tokens 1, TTFT), L = 8 / 32 / 128 / 512 shared tokens, under background load at fixed U; one engine
#   start per entry of SIDE_CHANNEL (vLLM: defences none + cache_salt in the same levels; SGLang: none).
#   ETHICS: only our own local engine (this step starts and stops it) and synthetic token ids.
# Run alone:  PLAN=l40s-box-side-channel SESSION_DIR=results/runs/x_session43a_l40s-box-side-channel bash scripts/ops/steps/side-channel.sh
#   (GPU: ~30 min per engine, estimate)
# Inputs:   VALIDATE_FROM's capacity-best config (model, workload + prompts of the background load, SGLang flags) ·
#           SIDE_CHANNEL = JSON (measure/side_channel.py parse_spec). Each entry stages its own engine venv.
# Outputs:  $SESSION_DIR/side-channel/<name>/{levels/U=<u>.{parquet,json}, salt_check.json, server.log, …} ·
#           side-channel/{report.md, side-channel.json, side-channel.csv} · side-channel/vllm-cache-salt.txt (where the
#           installed vLLM declares cache_salt in its request models; empty = not found)
# Read it:  side-channel/report.md: salt self-check per engine, then per engine x defence x U x L the hit / miss TTFT,
#           AUC, held-out TPR / FPR, cached tokens per class. Skipped (not marked done) when SESSION_DEADLINE leaves too
#           little time; a failed engine entry does not stop the others; a rerun with the same SESSION_ID reuses finished
#           levels. Dry run: the fake engine (toy prefix cache, honours cache_salt) stands in for every entry, --quick.
source "$(dirname "$0")/_lib.sh"; begin side-channel
if ! steps time-left --step side-channel; then log "side-channel skipped (time)"; exit 0; fi
: "${SIDE_CHANNEL:?side-channel needs SIDE_CHANNEL (JSON, measure/side_channel.py)}"
load_env
validate_source
QUICK=""; PRESET=""
if [ "$DRY" = 1 ]; then QUICK=--quick; PRESET=--no-engine-preset; fi
OUT="$SESSION_DIR/side-channel"
mkdir -p "$OUT"
ORIG_PY="${ENGINE_PYTHON:-}"
RC=0
while read -r NAME KIND; do
  if [ -n "$ORIG_PY" ]; then export ENGINE_PYTHON="$ORIG_PY"; else unset ENGINE_PYTHON; fi  # each entry stages its own venv
  cleanup_engines  # nothing of an earlier entry may hold the GPU
  engine_python "$KIND"
  if [ "$KIND" = vllm ] && [ "$DRY" != 1 ]; then  # does this vLLM know the per-request cache_salt? (salt_check.json decides)
    VLLM_DIR="$("$ENGINE_PYTHON" -c 'import os, vllm; print(os.path.dirname(vllm.__file__))')"
    grep -rln "cache_salt" "$VLLM_DIR/entrypoints" 2>/dev/null | tee "$OUT/vllm-cache-salt.txt" || true
    [ -s "$OUT/vllm-cache-salt.txt" ] || log "WARNING: no cache_salt in $VLLM_DIR/entrypoints: the defence arm will say 'ignored'"
  fi
  cli side_channel --experiment "$SRC/configs/$BEST.yaml" --spec "$SIDE_CHANNEL" --out "$OUT" \
    --engine-name "$NAME" --margin-s "${PLAN_MARGIN_S:-300}" $QUICK $PRESET || { log "WARNING: side-channel $NAME failed"; RC=1; }
done < <(steps side-channel-engines "$SIDE_CHANNEL")
cleanup_engines
[ "$RC" -eq 0 ] || exit "$RC"
finish_step

#!/usr/bin/env bash
# best-case — best-case throughput (plan best-case-l4, docs/notes/21): short prompts, fixed output, NO think time,
#   closed loop of C clients swept over C = 1 … 128, one engine start per entry of BEST_CASE.
# Run alone:  PLAN=best-case-l4 SESSION_DIR=results/runs/x_session20a_best-case-l4 bash scripts/ops/steps/best-case.sh
#   (GPU: ~0.7 h per engine, estimate)
# Inputs:   VALIDATE_FROM's capacity-best config (model, sampling, prompts: as validate.sh) · BEST_CASE = JSON
#           {concurrency, prompt_tokens, max_tokens, warmup_s, measure_s, engines: [{name, engine, engine_args}]}
#           (measure/domain/best_case.py). Each entry stages its own engine venv (vllm: ENGINE=vllm SLIM=1 bash
#           scripts/vendors/lightning/setup_studio.sh). A new engine = a new entry (+ its preset in configs/engines/).
# Outputs:  $SESSION_DIR/best-case/<name>/{levels/C=<n>.{json,parquet}, server.log, …} · best-case/{report.md, best-case.json}
# Read it:  best-case/report.md: per engine a table over C (aggregate tok/s, per-stream tok/s, TTFT / TPOT p50 / p90,
#           ok / failed) and the bandwidth-ceiling line. Skipped (not marked done) when SESSION_DEADLINE leaves too little
#           time; a failed engine entry does not stop the others; a rerun with the same SESSION_ID reuses finished levels.
#           Dry run: the fake engine stands in for every entry, --quick levels.
source "$(dirname "$0")/_lib.sh"; begin best-case
if ! steps time-left --step best-case; then log "best-case skipped (time)"; exit 0; fi
load_env
validate_source
QUICK=""; PRESET=""
if [ "$DRY" = 1 ]; then QUICK=--quick; PRESET=--no-engine-preset; fi
ORIG_PY="${ENGINE_PYTHON:-}"
RC=0
while read -r NAME KIND; do
  if [ -n "$ORIG_PY" ]; then export ENGINE_PYTHON="$ORIG_PY"; else unset ENGINE_PYTHON; fi  # each entry stages its own venv
  cleanup_engines  # nothing of an earlier entry may hold the GPU
  engine_python "$KIND"
  cli best_case --experiment "$SRC/configs/$BEST.yaml" --spec "$BEST_CASE" --out "$SESSION_DIR/best-case" \
    --engine-name "$NAME" --margin-s "${PLAN_MARGIN_S:-300}" $QUICK $PRESET || { log "WARNING: best-case $NAME failed"; RC=1; }
done < <(steps best-case-engines "$BEST_CASE")
cleanup_engines
[ "$RC" -eq 0 ] || exit "$RC"
finish_step

#!/usr/bin/env bash
# 02 quality pack — do FP8 / INT4 (weights, KV) answer as well as bf16, compared with a harmless bf16 change?
# Run alone:  SESSION_DIR=results/session4/x bash scripts/session4/02_quality.sh   (GPU: ~8 min per label, 5 labels)
# Inputs:   $SESSION_EXP "quality" (labels bf16 · fp8 · int4 · int4-kvfp8 · bf16-noise), preflight.json (INT4 labels
#           skipped when int4 failed), the held-out corpus (data/corpus, or QUALITY_CORPUS_DIR).
# Outputs:  $SESSION_DIR/quality/{raw/<label>.jsonl, labels.json, <label>.server.log} ·
#           report/{quality.md, quality.json} · quality_gate.json {label: {pass, reasons}}
# Read it:  ONE engine at a time (start → `cli.quality pack` → stop). quality.md = one row per label, deltas vs bf16.
#           quality_gate.json = the thresholds of docs/ops/quality-pack.md, widened where bf16-noise itself is worse;
#           only variants whose label passed can win step 04. A label that fails to start is recorded in labels.json
#           and the others go on; the step then exits 1 (not marked done) so a resume retries only the missing ones.
source "$(dirname "$0")/_lib.sh"; begin 02_quality
engine_python
RC=0
steps4 quality --session-exp "$SESSION_EXP" --preflight "$SESSION_DIR/preflight.json" --out "$SESSION_DIR/quality" \
  --reserve-min "${QUALITY_RESERVE_MIN:-125}" ${QUALITY_CORPUS_DIR:+--corpus-dir "$QUALITY_CORPUS_DIR"} || RC=$?
if ls "$SESSION_DIR"/quality/raw/*.jsonl >/dev/null 2>&1; then
  cli quality score --raw-dir "$SESSION_DIR/quality/raw" --reference "$QUALITY_REFERENCE" \
    --out "$SESSION_DIR/report/quality.md" ${QUALITY_CORPUS_DIR:+--corpus-dir "$QUALITY_CORPUS_DIR"} || RC=1
  [ -f "$SESSION_DIR/report/quality.json" ] && { steps4 gate --session-exp "$SESSION_EXP" \
    --scores "$SESSION_DIR/report/quality.json" --out "$SESSION_DIR/quality_gate.json" || RC=1; }
else
  log "no raw quality file: no gate (only bf16 variants can win)"; RC=1
fi
[ "$RC" -eq 0 ] || exit "$RC"
finish_step

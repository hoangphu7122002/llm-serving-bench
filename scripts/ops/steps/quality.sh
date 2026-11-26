#!/usr/bin/env bash
# quality — do the quantized variants (FP8 / INT4) answer as well as bf16, compared with a harmless bf16 change?
# Run alone:  PLAN=<plan> SESSION_DIR=results/runs/x_session<N>_<plan> bash scripts/ops/steps/quality.sh   (GPU)
# Mode (plan param QUALITY_MODE):
#   f7   (backends)    FP8 weights + KV vs the winner's bf16: two engines, ~15 min; 2 GPUs → one each.
#        Inputs:   configs/f7.json from step winner: bf16 winner and FP8 winner, mem-fraction-static 0.42 each on one
#                  GPU, or one GPU each when 2+ GPUs are visible (F7_GPUS, e.g. Modal L4:2).
#        Outputs:  $SESSION_DIR/{quality.json, kl.json, kl-noise.json, f7-{bf16,fp8,bf16-noise}.server.log}
#        Read it:  quality.json "within_noise" (= fp8_ok): true when KL(bf16‖FP8) ≤ max(3 × KL(bf16‖bf16, other
#                  attention kernel), 0.005) and top-1 agreement is within 2 points of the noise floor. Only then step
#                  capacity also measures best + FP8. Fails soft: on any error quality.json = {"ok": false, "error": …},
#                  FP8 stays off, the plan goes on. Dry run: fake engine + QUALITY_PROMPTS_FILE (one prompt per line) /
#                  QUALITY_N_PROMPTS.
#   engine (quality-vllm) quality pack of ONE labelled engine (another engine kind, e.g. vLLM) vs earlier sessions' raw files, ~25 min.
#        Inputs:   $QUALITY_EXP (labels as in pack; the measured label has its own `_engine`, e.g. vllm-default) ·
#                  QUALITY_MEASURE = comma-separated labels measured now (one engine kind) · REUSE_FROM = earlier run dirs holding
#                  the OTHER labels' complete raw files (reference, noise floor, SGLang FP8): never re-measured.
#        Outputs:  as pack, for the measured label(s) + reuse.json (where every other raw file came from)
#        Read it:  before staging the venv, `steps quality-check` stops the step (exit 1, no GPU cost) when a reused raw file is missing, has
#                  another n / seed / task count than the experiment, or > 5 % failed tasks. Then: stage the kind's venv (vllm archive
#                  ~/cache/vllm-venv.tar.zst) → start the engine → `cli quality pack --api vllm` → stop → score vs $QUALITY_REFERENCE → gate.
#                  quality_gate.json judges every label by the thresholds of docs/ops/quality-pack.md (noise label widens them).
#   pack (quant-cache) quality pack: FP8 / INT4 (weights, KV), ~8 min per label, 5 labels.
#        Inputs:   $SESSION_EXP "quality" (labels bf16 · fp8 · int4 · int4-kvfp8 · bf16-noise), preflight.json (INT4
#                  labels skipped when int4 failed), the held-out corpus (data/corpus, or QUALITY_CORPUS_DIR).
#                  REUSE_FROM=<earlier run dirs, comma-separated>: a label whose raw file there is complete (same n /
#                  seed, ≤ 5 % failed, same flags when that run saved configs/session.yaml) is copied, not measured.
#        Outputs:  $SESSION_DIR/quality/{raw/<label>.jsonl, labels.json, <label>.server.log} ·
#                  report/{quality.md, quality.json} · quality_gate.json {label: {pass, reasons}}
#        Read it:  ONE engine at a time (start → `cli.quality pack` → stop). quality.md = one row per label, deltas vs
#                  bf16. quality_gate.json = the thresholds of docs/ops/quality-pack.md, widened where bf16-noise itself
#                  is worse; only variants whose label passed can win step winner. A label that fails to start is
#                  recorded in labels.json and the others go on; the step then exits 1 (not marked done) so a resume
#                  retries only the missing ones.
source "$(dirname "$0")/_lib.sh"; begin quality
case "$QUALITY_MODE" in
f7)
  load_env
  engine_python
  # two GPUs (e.g. Modal L4:2): one engine per GPU — two engines on one L4 OOM with SGLang 0.5.20
  if [ -z "${F7_GPUS:-}" ] && [ "$(nvidia-smi -L 2>/dev/null | wc -l)" -ge 2 ]; then export F7_GPUS=0,1; fi
  steps quality-f7 --f7 "$SESSION_DIR/configs/f7.json" --out "$SESSION_DIR" --n-prompts "${QUALITY_N_PROMPTS:-200}" \
    ${QUALITY_PROMPTS_FILE:+--prompts-file "$QUALITY_PROMPTS_FILE"}
  ;;
pack)
  engine_python
  RC=0
  cp "$SESSION_EXP" "$SESSION_DIR/configs/session.yaml"  # lets a later session check flags before reusing raw files
  if [ -n "${REUSE_FROM:-}" ]; then  # complete raw files of earlier runs stand in for those labels (reuse.json)
    steps reuse quality --from "$REUSE_FROM" --exp "$SESSION_EXP" --session-dir "$SESSION_DIR" || log "WARNING: reuse failed"
  fi
  steps quality --session-exp "$SESSION_EXP" --preflight "$SESSION_DIR/preflight.json" --out "$SESSION_DIR/quality" \
    --reserve-min "${QUALITY_RESERVE_MIN:-125}" ${QUALITY_CORPUS_DIR:+--corpus-dir "$QUALITY_CORPUS_DIR"} || RC=$?
  if ls "$SESSION_DIR"/quality/raw/*.jsonl >/dev/null 2>&1; then
    cli quality score --raw-dir "$SESSION_DIR/quality/raw" --reference "$QUALITY_REFERENCE" \
      --out "$SESSION_DIR/report/quality.md" ${QUALITY_CORPUS_DIR:+--corpus-dir "$QUALITY_CORPUS_DIR"} || RC=1
    [ -f "$SESSION_DIR/report/quality.json" ] && { steps gate --session-exp "$SESSION_EXP" \
      --scores "$SESSION_DIR/report/quality.json" --out "$SESSION_DIR/quality_gate.json" || RC=1; }
  else
    log "no raw quality file: no gate (only bf16 variants can win)"; RC=1
  fi
  [ "$RC" -eq 0 ] || exit "$RC"
  ;;
engine)
  Q_EXP="${QUALITY_EXP:-$SESSION_EXP}"
  RC=0
  cp "$Q_EXP" "$SESSION_DIR/configs/session.yaml"
  if [ -n "${REUSE_FROM:-}" ]; then  # the other labels' raw files (never re-measured); the measured label is always measured
    steps reuse quality --from "$REUSE_FROM" --exp "$Q_EXP" --session-dir "$SESSION_DIR" --skip "$QUALITY_MEASURE" \
      || log "WARNING: reuse failed"
  fi
  # a missing / incompatible reused file would make the comparison meaningless: stop now, before any GPU cost
  steps quality-check --session-exp "$Q_EXP" --raw-dir "$SESSION_DIR/quality/raw" --measure "$QUALITY_MEASURE" || {
    log "FATAL: reused quality raw files not usable (REUSE_FROM=${REUSE_FROM:-unset}); on the Studio they are git-ignored files of the earlier" \
        "runs, else: make runs-pull SESSION=runs/<name> ARGS=\"--include 'quality/raw/*'\""; exit 1; }
  engine_python "$(steps label-kind --session-exp "$Q_EXP" --labels "$QUALITY_MEASURE")"
  steps quality --session-exp "$Q_EXP" --preflight "$SESSION_DIR/preflight.json" --out "$SESSION_DIR/quality" \
    --only "$QUALITY_MEASURE" --reserve-min "${QUALITY_RESERVE_MIN:-5}" ${QUALITY_CORPUS_DIR:+--corpus-dir "$QUALITY_CORPUS_DIR"} || RC=$?
  cli quality score --raw-dir "$SESSION_DIR/quality/raw" --reference "$QUALITY_REFERENCE" \
    --out "$SESSION_DIR/report/quality.md" ${QUALITY_CORPUS_DIR:+--corpus-dir "$QUALITY_CORPUS_DIR"} || RC=1
  [ -f "$SESSION_DIR/report/quality.json" ] && { steps gate --session-exp "$Q_EXP" \
    --scores "$SESSION_DIR/report/quality.json" --out "$SESSION_DIR/quality_gate.json" || RC=1; }
  [ "$RC" -eq 0 ] || exit "$RC"
  ;;
*) echo "unknown QUALITY_MODE=$QUALITY_MODE (f7|pack|engine)"; exit 2 ;;
esac
finish_step

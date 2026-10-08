#!/usr/bin/env bash
# 04 quality — does FP8 (weights + KV) change the answers more than a harmless bf16 change does?
# Run alone:  SESSION_DIR=results/session3/x bash scripts/session3/04_quality.sh   (GPU: two engines, ~15 min; 2 GPUs → one each)
# Inputs:   configs/f7.json from step 03: bf16 winner and FP8 winner, mem-fraction-static 0.42 each on one GPU,
#           or one GPU each when 2+ GPUs are visible (F7_GPUS, e.g. Modal L4:2).
# Outputs:  $SESSION_DIR/{quality.json, kl.json, kl-noise.json, f7-{bf16,fp8,bf16-noise}.server.log}
# Read it:  quality.json "within_noise" (= fp8_ok): true when KL(bf16‖FP8) ≤ max(3 × KL(bf16‖bf16, other attention kernel), 0.005) and
#           top-1 agreement is within 2 points of the noise floor. Only then step 05 also measures best + FP8.
#           Fails soft: on any error quality.json = {"ok": false, "error": …}, FP8 stays off, the session goes on.
#           Dry run: fake engine + QUALITY_PROMPTS_FILE (one prompt per line) / QUALITY_N_PROMPTS.
source "$(dirname "$0")/_lib.sh"; begin 04_quality
load_env
engine_python
# two GPUs (e.g. Modal L4:2): one engine per GPU — two engines on one L4 OOM with SGLang 0.5.20
if [ -z "${F7_GPUS:-}" ] && [ "$(nvidia-smi -L 2>/dev/null | wc -l)" -ge 2 ]; then export F7_GPUS=0,1; fi
steps quality --f7 "$SESSION_DIR/configs/f7.json" --out "$SESSION_DIR" --n-prompts "${QUALITY_N_PROMPTS:-200}" \
  ${QUALITY_PROMPTS_FILE:+--prompts-file "$QUALITY_PROMPTS_FILE"}
finish_step

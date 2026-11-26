#!/usr/bin/env bash
# preflight (record + smoke) — which code / GPU / SGLang, and do the INT4 weights and HiCache start at all? (~5 min)
# Run alone:  PLAN=quant-cache SESSION_DIR=results/runs/x_session<N>_<plan> bash scripts/ops/steps/preflight.sh        (on the Studio)
# Inputs:   $SESSION_EXP (configs/experiments/g4-session.yaml: base flags + preflight engines), the GPU.
# Outputs:  $SESSION_DIR/{git-log.txt, nvidia-smi.txt, sglang-help.txt, preflight.json, preflight/<engine>.server.log}
# Read it:  preflight.json {int4_ok, hicache_ok, generate_ok, errors, missing_flags, engines}. Each engine must reach
#           /health and answer one chat request; /generate must return prompt logprobs (the quality pack needs
#           them). Later steps read it: INT4 labels / variants are dropped when int4_ok is false, the HiCache run
#           when hicache_ok is false. Never fails the plan: a missing flag or a dead engine is recorded.
#           Dry run: no record files, the smoke engines are the fake engine.
source "$(dirname "$0")/_lib.sh"; begin preflight
HELP_FILE=""
if [ "$DRY" != "1" ]; then
  { git log -1 2>/dev/null || echo "commit ${BENCH_GIT_COMMIT:-unknown} (no .git here)"; } | tee "$SESSION_DIR/git-log.txt"
  engine_python
  nvidia-smi | tee "$SESSION_DIR/nvidia-smi.txt" || true
  "$ENGINE_PYTHON" -m sglang.launch_server --help >"$SESSION_DIR/sglang-help.txt" 2>&1 || true
  HELP_FILE="$SESSION_DIR/sglang-help.txt"
fi
steps preflight --session-exp "$SESSION_EXP" --out "$SESSION_DIR" ${HELP_FILE:+--help-file "$HELP_FILE"}
finish_step

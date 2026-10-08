#!/usr/bin/env bash
# 01 record — which code and which SGLang did this session use, and does it know the flags we pass?
# Run alone:  SESSION_DIR=results/session3/x bash scripts/session3/01_record.sh        (on the Studio)
# Inputs:   the checkout, the staged venv ($ENGINE_PYTHON, default from stage_env.sh), the GPU.
# Outputs:  $SESSION_DIR/{git-log.txt, nvidia-smi.txt, sglang-help.txt}
# Read it:  sglang-help.txt = the engine's own flag list for this version. The step fails in seconds if a flag the
#           session uses is missing (cheaper than discovering it after the probe). Skipped when DRY=1.
source "$(dirname "$0")/_lib.sh"; begin 01_record
{ git log -1 2>/dev/null || echo "commit ${BENCH_GIT_COMMIT:-unknown} (dirty=${BENCH_GIT_DIRTY:-?}, no .git here)"; } \
  | tee "$SESSION_DIR/git-log.txt"
engine_python
nvidia-smi | tee "$SESSION_DIR/nvidia-smi.txt"
"$ENGINE_PYTHON" -m sglang.launch_server --help >"$SESSION_DIR/sglang-help.txt" 2>&1 || true
[ -s "$SESSION_DIR/sglang-help.txt" ] || { echo "no sglang --help output"; exit 1; }
for flag in attention-backend sampling-backend kv-cache-dtype mem-fraction-static chunked-prefill-size; do
  grep -q -- "--$flag" "$SESSION_DIR/sglang-help.txt" || { echo "flag --$flag missing in this sglang"; exit 1; }
done
finish_step

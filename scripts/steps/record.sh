#!/usr/bin/env bash
# record — which code and which SGLang did this run use, and does it know the flags we pass?
# Run alone:  PLAN=backends SESSION_DIR=results/runs/x_session<N>_<plan> bash scripts/steps/record.sh        (on the Studio)
# Inputs:   the checkout, the staged venv ($ENGINE_PYTHON, default from stage_env.sh), the GPU.
# Outputs:  $SESSION_DIR/{git-log.txt, nvidia-smi.txt (+ topo -m), sglang-help.txt}
# Read it:  sglang-help.txt = the engine's own flag list for this version. The step fails in seconds if a flag the
#           run uses is missing (cheaper than discovering it after the probe). Skipped when DRY=1 (plan dry_skip).
source "$(dirname "$0")/_lib.sh"; begin record
{ git log -1 2>/dev/null || echo "commit ${BENCH_GIT_COMMIT:-unknown} (dirty=${BENCH_GIT_DIRTY:-?}, no .git here)"; } \
  | tee "$SESSION_DIR/git-log.txt"
engine_python
nvidia-smi | tee "$SESSION_DIR/nvidia-smi.txt"
# several GPUs (plans two-l4-*): how they are linked (PCIe / NVLink, P2P) — what tensor parallel all-reduce gets
nvidia-smi topo -m 2>&1 | tee -a "$SESSION_DIR/nvidia-smi.txt" || true
"$ENGINE_PYTHON" -m sglang.launch_server --help >"$SESSION_DIR/sglang-help.txt" 2>&1 || true
[ -s "$SESSION_DIR/sglang-help.txt" ] || { echo "no sglang --help output"; exit 1; }
for flag in attention-backend sampling-backend kv-cache-dtype mem-fraction-static chunked-prefill-size; do
  grep -q -- "--$flag" "$SESSION_DIR/sglang-help.txt" || { echo "flag --$flag missing in this sglang"; exit 1; }
done
finish_step

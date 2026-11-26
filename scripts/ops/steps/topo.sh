#!/usr/bin/env bash
# topo — how are GPU0 and GPU1 linked? NVLink gate of plan dynamo-a100 (runbook docs/ops/plans/dynamo-a100.md). GPU: ~1 min.
# Run alone:  PLAN=dynamo-a100 SESSION_DIR=results/runs/x_session31a_dynamo-a100 bash scripts/ops/steps/topo.sh
# Inputs:   the GPUs; VALIDATE_ENGINE's venv for the probe (ENGINE_PYTHON_<KIND>, torch + nixl in the Dynamo image).
# Outputs:  $SESSION_DIR/{topo.txt (nvidia-smi topo -m), nvlink.txt (nvidia-smi nvlink -s), link-probe.txt (link_probe.py: copy GB/s
#           both ways, peer access, one NIXL / UCX WRITE GPU1 -> GPU0), topo.json {ok, nvlink, source, …}}. All printed to the log.
# Read it:  ok true only when NVLink is shown: topo -m "NV<n>" between GPU0 and GPU1, else `nvlink -s` active links on both, else
#           copy >= 80 GB/s both ways (scripts/ops/plan_steps.py topo_verdict). ok false or unknown → this step FAILS and the validate /
#           dynamo-matrix steps skip themselves (they read topo.json): the run ends after report / push, ~5 min of GPU.
#           link-probe "nixl": ok false = NIXL / UCX does not start here (note 19: gVisor, scandir(/sys/class/net)) → the disagg
#           variant will not start either; the agg variants still run. Dry run: skipped (plan dry_skip).
source "$(dirname "$0")/_lib.sh"; begin topo
KIND=sglang
[ -n "${VALIDATE_ENGINE:-}" ] && KIND="$(steps engine-kind "$VALIDATE_ENGINE")"
engine_python "$KIND"
log "nvidia-smi topo -m"
nvidia-smi topo -m 2>&1 | tee "$SESSION_DIR/topo.txt" || true
log "nvidia-smi nvlink -s"
nvidia-smi nvlink -s 2>&1 | tee "$SESSION_DIR/nvlink.txt" || true
log "link probe (copy GB/s, peer access, NIXL WRITE)"
timeout 300 "${ENGINE_PYTHON:-python3}" scripts/vendors/dynamo/link_probe.py --nixl 2>&1 | tee "$SESSION_DIR/link-probe.txt" || true
steps topo --topo "$SESSION_DIR/topo.txt" --nvlink "$SESSION_DIR/nvlink.txt" --probe "$SESSION_DIR/link-probe.txt" \
  --out "$SESSION_DIR/topo.json"
steps topo-ok "$SESSION_DIR/topo.json" || { log "STOP: no NVLink between GPU0 and GPU1 (topo.json): the plan measures nothing"; exit 1; }
finish_step

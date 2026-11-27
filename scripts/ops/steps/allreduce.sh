#!/usr/bin/env bash
# allreduce — what does one NCCL all-reduce cost between the run's GPUs, at the sizes SGLang TP=2 sends? (plan
# l40s-box-tp2-pcie, 40i). GPU: ~2-4 min on 2 GPUs, before any engine starts.
# Run alone:  PLAN=l40s-box-tp2-pcie SESSION_DIR=results/runs/x_session40i_l40s-box-tp2-pcie bash scripts/ops/steps/allreduce.sh
# Inputs:   the SGLang venv's torch + NCCL (engine_python sglang: the same NCCL TP=2 uses) · CUDA_VISIBLE_DEVICES (the
#           box session's --gpus) · ALLREDUCE_NPROC (default 2) · ALLREDUCE_MODES (default eager,graph).
# Outputs:  $SESSION_DIR/allreduce/{allreduce.csv, allreduce.log (stdout + NCCL_DEBUG=INFO: the transport NCCL chose)}
# Read it:  allreduce.csv, one row per mode x size (src/ops/box/allreduce_bench.py): lat_us, busbw_gbps, and on decode rows
#           decode_step_ms = 72 all-reduces of one Qwen3-4B decode step; divide by the validate-* arms' TPOT for the
#           all-reduce share. allreduce.log "via SHM" / "via P2P" = the path the bytes took. torchrun processes inherit
#           SESSION_ID (kill_own scope); bounded by `timeout`. Dry run: skipped (plan dry_skip; needs 2 GPUs + NCCL).
source "$(dirname "$0")/_lib.sh"; begin allreduce
engine_python sglang
OUT="$SESSION_DIR/allreduce"
mkdir -p "$OUT"
log "NCCL all_reduce bench: ${ALLREDUCE_NPROC:-2} ranks, GPUs ${CUDA_VISIBLE_DEVICES:-all}"
rc=0
{ NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH,ENV timeout -k 30 900 "${ENGINE_PYTHON:-python3}" -m torch.distributed.run \
    --standalone --nproc-per-node "${ALLREDUCE_NPROC:-2}" src/ops/box/allreduce_bench.py \
    --out "$OUT/allreduce.csv" --modes "${ALLREDUCE_MODES:-eager,graph}" 2>&1 | tee "$OUT/allreduce.log"; } || rc=$?
if [ "$rc" -ne 0 ] || [ ! -s "$OUT/allreduce.csv" ]; then log "all_reduce bench failed (exit $rc, see $OUT/allreduce.log)"; exit 1; fi
grep -E "via (SHM|P2P|NET)|Channel 00" "$OUT/allreduce.log" | head -4 || true
finish_step

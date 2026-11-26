#!/usr/bin/env bash
# CUDA_HOME for FlashInfer's JIT on the shared box (the box has no system CUDA toolkit and we have no root): a symlink overlay of the
# nvidia-cuda-* pip wheels already in an engine venv, plus the two names the linker wants (libcudart.so,
# lib64/stubs/libcuda.so -> the driver's libcuda.so.1). Idempotent; writes only under OUT.
# usage: cuda_home.sh <venv> <out dir>      (2026-11-27: 40a failed on "Could not find nvcc", then "-lcudart")
set -euo pipefail
VENV=$1 OUT=$2
CU=$(ls -d "$VENV"/lib/python3.*/site-packages/nvidia/cu13 | head -1)
mkdir -p "$OUT/lib64/stubs" "$(dirname "$OUT")/tools"
for d in bin include nvvm cccl; do [ -e "$CU/$d" ] && ln -sfn "$CU/$d" "$OUT/$d"; done
for f in "$CU"/lib/*; do ln -sf "$f" "$OUT/lib64/$(basename "$f")"; done
ln -sf "$CU/lib/libcudart.so.13" "$OUT/lib64/libcudart.so"
DRV=$(ldconfig -p | awk '/libcuda\.so\.1 .*x86-64/{print $NF; exit}')
ln -sf "$DRV" "$OUT/lib64/stubs/libcuda.so"
ln -sf "$VENV/bin/ninja" "$(dirname "$OUT")/tools/ninja"   # FlashInfer runs `ninja` from PATH
"$OUT/bin/nvcc" --version | tail -1
echo "cuda_home ok: $OUT (driver lib $DRV)"

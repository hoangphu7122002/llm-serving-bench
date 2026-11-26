#!/usr/bin/env bash
# CUDA_HOME for FlashInfer's JIT on the shared box (the box has no system CUDA toolkit and we have no root).
# 1. pip-installs the CUDA <ver> compiler wheels (nvcc, crt, nvvm, runtime headers, cccl) into OUT-<ver>-wheels,
#    matching the CUDA torch was built for: the engine venvs carry nvcc 13.5 but runtime headers 13.0, and
#    cccl refuses that mix ("CUDA compiler and CUDA toolkit headers are incompatible").
# 2. builds OUT, a symlink overlay of those wheels, plus the two names the linker wants (libcudart.so,
#    lib64/stubs/libcuda.so -> the driver's libcuda.so.1); links ninja (from VENV) into <parent of OUT>/tools.
# Idempotent; writes only under OUT, its wheel dir and tools.
# usage: cuda_home.sh <venv with ninja> <out dir> [cuda version, default 13.0]
# 2026-11-27: 40a failed on "Could not find nvcc", then "-lcudart", then the 13.5/13.0 header mismatch; 40e on curand.h.
set -euo pipefail
VENV=$1 OUT=$2 VER=${3:-13.0}
WHEELS="$OUT-$VER-wheels"
# curand headers for FlashInfer's sampling kernels (vLLM 40e: "curand.h: No such file"), same version as the venv
CURAND=$(ls -d "$VENV"/lib/python3.*/site-packages/nvidia_curand-*.dist-info | head -1 | sed 's/.*nvidia_curand-//; s/.dist-info//')
PKGS=("nvidia-cuda-nvcc==$VER.*" "nvidia-cuda-crt==$VER.*" "nvidia-nvvm==$VER.*" "nvidia-cuda-runtime==$VER.*"
      "nvidia-cuda-cccl==$VER.*" "nvidia-curand==$CURAND")
if [ "$(cat "$WHEELS/.pkgs" 2>/dev/null)" != "${PKGS[*]}" ]; then
  uv pip install --python "$VENV/bin/python" --target "$WHEELS" "${PKGS[@]}"
  echo "${PKGS[*]}" > "$WHEELS/.pkgs"
fi
CU="$WHEELS/nvidia/cu13"
rm -rf "$OUT"
mkdir -p "$OUT/lib64/stubs" "$(dirname "$OUT")/tools"
for d in bin include nvvm; do ln -sfn "$CU/$d" "$OUT/$d"; done
for f in "$CU"/lib/*; do ln -sf "$f" "$OUT/lib64/$(basename "$f")"; done
ln -sf "$CU/lib/libcudart.so.13" "$OUT/lib64/libcudart.so"
DRV=$(ldconfig -p | awk '/libcuda\.so\.1 .*x86-64/{print $NF; exit}')
ln -sf "$DRV" "$OUT/lib64/stubs/libcuda.so"
ln -sf "$VENV/bin/ninja" "$(dirname "$OUT")/tools/ninja"   # FlashInfer runs `ninja` from PATH
"$OUT/bin/nvcc" --version | tail -1
echo "cuda_home ok: $OUT (CUDA $VER wheels in $WHEELS, driver lib $DRV)"

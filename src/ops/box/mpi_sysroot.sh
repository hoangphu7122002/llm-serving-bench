#!/usr/bin/env bash
# OpenMPI for the TensorRT-LLM pip wheel on the shared box, with no root rights (src/ops/box/cli.py setup --engine trtllm).
# A throwaway ubuntu:24.04 container (= the box's OS) downloads libopenmpi-dev and its dependencies as .deb files;
# each is unpacked with `dpkg -x` into SYSROOT (inside our root). Nothing is installed on the host; sessions point
# LD_LIBRARY_PATH / OPAL_PREFIX at SYSROOT. Idempotent: skips when libmpi is already there.
#   bash src/ops/box/mpi_sysroot.sh /home/app/phunguyen/triton/home/sysroot
set -euo pipefail
SYSROOT="${1:?usage: mpi_sysroot.sh SYSROOT}"
LIB="$SYSROOT/usr/lib/x86_64-linux-gnu"
if ls "$LIB"/libmpi.so* >/dev/null 2>&1; then echo "[mpi] already in $LIB"; exit 0; fi
mkdir -p "$SYSROOT"
docker run --rm -v "$SYSROOT":/out ubuntu:24.04 bash -c "
  set -e
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends --download-only libopenmpi-dev >/dev/null
  for d in /var/cache/apt/archives/*.deb; do dpkg -x \"\$d\" /out; done
  chown -R $(id -u):$(id -g) /out"
ls "$LIB"/libmpi.so* && du -sh "$SYSROOT"

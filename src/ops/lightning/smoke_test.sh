#!/usr/bin/env bash
# S1 smoke test — run ON the Studio after switching to a GPU machine. ~5–10 min on L4.
#
#   bash scripts/vendors/lightning/smoke_test.sh                        # Qwen2.5-0.5B
#   MODEL=~/models/qwen2.5-1.5b-instruct bash scripts/vendors/lightning/smoke_test.sh
#
# Cases (see docs/plan/roadmap.md S1):
#   1. nvidia-smi — driver new enough for torch cu130 (>= 580)? aborts if not
#   preflight — python env imports + CUDA + Triton JIT + sglang scheduler import; aborts if not
#              (PREFLIGHT_ONLY=1 stops here: cheap env check, e.g. on T4)
#   2. docker --gpus all — can containers see the GPU? (decides Triton on Lightning vs RunPod)
#   3. SGLang server up + one streaming request (TTFT ≈ curl time_starttransfer)
#   4. sglang.bench_serving random-ids 512 in / 128 out, 50 prompts, concurrency 1 and 16
#
# Outputs: results/explore/<date>_smoke_<gpu>/ with command.txt, nvidia-smi.txt, docker-gpu.txt,
#          server.log, first_request.txt, bench_c<N>.txt (stdout) + bench_c<N>.jsonl (bench_serving output)
set -uo pipefail
cd "$(dirname "$0")/../../.."

MODEL="${MODEL:-$HOME/models/qwen2.5-0.5b-instruct}"
# local-disk copy of the venv (fast imports, see stage_env.sh); fall back to the synced venv (slow first import)
PY="${PY:-$(bash scripts/vendors/lightning/stage_env.sh || echo "$HOME/venvs/sglang/bin/python")}"
PORT="${PORT:-30000}"
# FlashInfer (SGLang's default attention) JIT-compiles kernels with nvcc, which the Studio doesn't have → use
# Triton kernels (compiled by Triton's bundled ptxas). Override e.g. SERVER_ARGS="" to try the defaults.
SERVER_ARGS="${SERVER_ARGS---attention-backend triton --sampling-backend pytorch}"   # "-" not ":-": empty = SGLang defaults
export PATH="$(dirname "$PY"):$PATH"   # venv bin (ninja etc.) — we call python directly, not an activated venv
CUDA_IMAGE="${CUDA_IMAGE:-nvidia/cuda:13.0.0-base-ubuntu24.04}"
CONCURRENCIES="${CONCURRENCIES:-1 16}"

log() { printf '\n[smoke %s] %s\n' "$(date +%H:%M:%S)" "$*"; }

gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 | tr ' ' '-' | tr -cd '[:alnum:]-')
[ -n "$gpu" ] || { echo "no GPU visible — switch the Studio to a GPU machine first"; exit 1; }
OUT="results/explore/$(date +%Y%m%d-%H%M)_smoke_${gpu}"
mkdir -p "$OUT"
echo "MODEL=$MODEL SERVER_ARGS='$SERVER_ARGS' CONCURRENCIES='$CONCURRENCIES' bash $0 $* (git $(git rev-parse --short HEAD))" > "$OUT/command.txt"

log "case 1: driver"
nvidia-smi | tee "$OUT/nvidia-smi.txt"
driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
if [ "${driver%%.*}" -lt 580 ]; then
  log "driver $driver < 580: torch cu130 won't run — aborting (pin an older torch/sglang)"; exit 1
fi

log "preflight: python env on this machine (each check = a failure we hit on 2026-09-26, see docs/notes/01)"
if ! "$PY" - <<'EOF' 2>&1 | tee "$OUT/preflight.txt"
import re, sysconfig, os                        # stdlib present? (Studio disk sync lag after switch)
assert os.path.exists(os.path.join(sysconfig.get_paths()["include"], "Python.h")), "no Python.h"
import torch
assert torch.cuda.is_available(), "torch sees no CUDA device"
print("torch", torch.__version__, "|", torch.cuda.get_device_name(0), "| cap", torch.cuda.get_device_capability(0))
x = torch.randn(1024, 1024, device="cuda"); torch.cuda.synchronize(); print("cuda matmul ok", float((x @ x).sum()) != 0)
import triton
triton.runtime.driver.active.get_current_device(); print("triton JIT driver ok")   # needs gcc + Python.h
import sglang.srt.managers.scheduler                                              # import chain that hit deep_ep
print("sglang", __import__("sglang").__version__, "scheduler import ok")
EOF
then
  log "PREFLIGHT FAILED — aborting before launching anything"; exit 1
fi
log "PREFLIGHT OK"
[ "${PREFLIGHT_ONLY:-0}" = 1 ] && { log "PREFLIGHT_ONLY=1 → done → $OUT"; exit 0; }

log "case 2: docker --gpus all"
if docker run --rm --gpus all "$CUDA_IMAGE" nvidia-smi -L > "$OUT/docker-gpu.txt" 2>&1; then
  log "DOCKER_GPU=ok: $(cat "$OUT/docker-gpu.txt")"
else
  log "DOCKER_GPU=fail (see docker-gpu.txt) — continuing"
fi

log "case 3: launch SGLang ($MODEL)"
# shellcheck disable=SC2086  # SERVER_ARGS is intentionally word-split
"$PY" -m sglang.launch_server --model-path "$MODEL" --host 127.0.0.1 --port "$PORT" $SERVER_ARGS > "$OUT/server.log" 2>&1 &
server=$!
trap 'kill $server 2>/dev/null; wait $server 2>/dev/null' EXIT
for _ in $(seq 1 180); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break
  kill -0 $server 2>/dev/null || { log "server died — tail server.log:"; tail -30 "$OUT/server.log"; exit 1; }
  sleep 2
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { log "server not ready after 6 min"; tail -30 "$OUT/server.log"; exit 1; }
log "server ready"

timing=$(curl -sN "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"default","stream":true,"max_tokens":64,"messages":[{"role":"user","content":"Explain the KV cache in two sentences."}]}' \
  -w 'TTFT_approx_s=%{time_starttransfer} E2E_s=%{time_total}' -o "$OUT/first_request.txt")
echo "$timing" | tee -a "$OUT/first_request.txt"

log "case 4: bench_serving"
for c in $CONCURRENCIES; do
  "$PY" -m sglang.bench_serving --backend sglang --host 127.0.0.1 --port "$PORT" \
    --dataset-name random-ids --random-input-len 512 --random-output-len 128 --random-range-ratio 1 \
    --num-prompts 50 --max-concurrency "$c" --disable-tqdm \
    --output-file "$OUT/bench_c$c.jsonl" 2>&1 | tee "$OUT/bench_c$c.txt" | grep -E "Concurrency|throughput|TTFT|TPOT|ITL"
done

log "done → $OUT"

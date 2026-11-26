#!/usr/bin/env bash
# launch.sh — NVIDIA Dynamo (vLLM backend) on ONE node with 2 GPUs, as ONE "engine" for the harness (plan dynamo-a100,
# runbook docs/ops/plans/dynamo-a100.md). Started by measure/adapters/engine.py (preset configs/engines/dynamo-vllm.yaml, kind dynamo)
# in its own process group: stopping the engine kills this script AND every child below (SIGTERM to the group).
#
#   bash scripts/vendors/dynamo/launch.sh --python PY --port P --model PATH [--layout agg|disagg] [--router kv|round-robin]
#        [--served-model-name default] [--block-size 64] [--max-num-batched-tokens 256] [--prefill-max-num-batched-tokens 2048]
#        [--gpu-memory-utilization 0.90] [--max-model-len 32768] [--kv-connector NixlConnector] [--metrics-every-s 5]
#
# Layouts (commands follow the v1.6.0 examples examples/backends/vllm/launch/agg_router.sh and disagg.sh, minus --enforce-eager):
#   agg     worker A on GPU0 + worker B on GPU1, identical (KV events on both), frontend --router-mode <router> in front
#   disagg  decode worker on GPU0 (kv_consumer) + prefill worker on GPU1 (kv_producer, KV events), KV moved by NIXL GPU1 -> GPU0;
#           the frontend sees a prefill worker and routes prefill first (with one worker per role the router has no choice)
# Ports (all from P, so two launches never clash): frontend P · worker system / metrics P+1, P+2 · KV-event ZMQ P+11, P+12 ·
#   NIXL side channel P+21, P+22.
# Discovery: file store (DYN_DISCOVERY_BACKEND=file, a fresh DYN_FILE_KV dir per launch), request plane tcp, event plane zmq =
#   no etcd / NATS (v1.6.0 frontend_args.py defaults are tcp / zmq; that the workers need no etcd with file discovery is UNVERIFIED:
#   the vLLM backend overview still says the launch scripts expect etcd + NATS; the record step and the first ready check show it).
# Outputs: stdout (the harness's server.log): every line prefixed [frontend] / [worker0] / [worker1] / [prefill] / [decode] / [scrape];
#   dynamo-metrics.jsonl (scrape.py: /metrics of the frontend and both workers every N s) at $DYNAMO_METRICS_OUT
#   (default $SESSION_DIR/dynamo-metrics.jsonl; the dynamo-matrix step sets one per variant).
# Exit: when any child exits, everything is stopped and the script exits 1 (the harness then reports the engine log tail).
set -uo pipefail
cd "$(dirname "$0")/../../.."
PY="" PORT="" MODEL="" LAYOUT=agg ROUTER=kv NAME=default BLOCK=64 BUDGET=256 PBUDGET=2048 GMU=0.90 MAXLEN=32768
CONNECTOR=NixlConnector EVERY=5
while [ $# -gt 0 ]; do
  case "$1" in
  --python) PY="$2" ;;
  --port) PORT="$2" ;;
  --model) MODEL="$2" ;;
  --layout) LAYOUT="$2" ;;
  --router) ROUTER="$2" ;;
  --served-model-name) NAME="$2" ;;
  --block-size) BLOCK="$2" ;;
  --max-num-batched-tokens) BUDGET="$2" ;;
  --prefill-max-num-batched-tokens) PBUDGET="$2" ;;
  --gpu-memory-utilization) GMU="$2" ;;
  --max-model-len) MAXLEN="$2" ;;
  --kv-connector) CONNECTOR="$2" ;;
  --metrics-every-s) EVERY="$2" ;;
  *) echo "[launch] unknown flag $1"; exit 2 ;;
  esac
  shift 2
done
: "${PY:?--python}" "${PORT:?--port}" "${MODEL:?--model}"
case "$LAYOUT" in agg | disagg) ;; *) echo "[launch] --layout agg|disagg, got $LAYOUT"; exit 2 ;; esac

export PYTHONHASHSEED=0                                  # block hashes must agree across processes (KV router)
export DYN_DISCOVERY_BACKEND=file DYN_REQUEST_PLANE=tcp DYN_EVENT_PLANE=zmq
DYN_FILE_KV="$(mktemp -d "${TMPDIR:-/tmp}/dynamo_kv.XXXXXX")"; export DYN_FILE_KV
OUT="${DYNAMO_METRICS_OUT:-${SESSION_DIR:-/tmp}/dynamo-metrics.jsonl}"
mkdir -p "$(dirname "$OUT")"

events() {  # vLLM KV-event publisher (ZMQ) on port $1: the KV router's view of each worker's cache
  printf '{"publisher":"zmq","topic":"kv-events","endpoint":"tcp://*:%s","enable_kv_cache_events":true}' "$1"
}
PIDS=() ROLES=()
run() {  # run ROLE ENV… -- CMD…: one child, its output prefixed with [ROLE] on our stdout
  local role="$1"; shift
  local envs=()
  while [ "$1" != "--" ]; do envs+=("$1"); shift; done
  shift
  echo "[launch] $role: ${envs[*]:-} $*"
  env ${envs[@]+"${envs[@]}"} "$@" > >(sed -u "s/^/[$role] /") 2>&1 &
  PIDS+=("$!") ROLES+=("$role")
}
COMMON=(--model "$MODEL" --served-model-name "$NAME" --block-size "$BLOCK" --gpu-memory-utilization "$GMU"
  --max-model-len "$MAXLEN")
if [ "$LAYOUT" = agg ]; then
  for i in 0 1; do
    run "worker$i" CUDA_VISIBLE_DEVICES=$i DYN_SYSTEM_PORT=$((PORT + 1 + i)) VLLM_NIXL_SIDE_CHANNEL_PORT=$((PORT + 21 + i)) -- \
      "$PY" -m dynamo.vllm "${COMMON[@]}" --max-num-batched-tokens "$BUDGET" --kv-events-config "$(events $((PORT + 11 + i)))"
  done
else
  run decode CUDA_VISIBLE_DEVICES=0 DYN_SYSTEM_PORT=$((PORT + 1)) VLLM_NIXL_SIDE_CHANNEL_PORT=$((PORT + 21)) -- \
    "$PY" -m dynamo.vllm "${COMMON[@]}" --max-num-batched-tokens "$BUDGET" --disaggregation-mode decode \
    --kv-transfer-config "{\"kv_connector\":\"$CONNECTOR\",\"kv_role\":\"kv_consumer\"}"
  run prefill CUDA_VISIBLE_DEVICES=1 DYN_SYSTEM_PORT=$((PORT + 2)) VLLM_NIXL_SIDE_CHANNEL_PORT=$((PORT + 22)) \
    DYN_WORKER_GRACEFUL_SHUTDOWN_TIMEOUT=60 -- \
    "$PY" -m dynamo.vllm "${COMMON[@]}" --max-num-batched-tokens "$PBUDGET" --disaggregation-mode prefill \
    --kv-transfer-config "{\"kv_connector\":\"$CONNECTOR\",\"kv_role\":\"kv_producer\"}" --kv-events-config "$(events $((PORT + 12)))"
fi
run frontend -- "$PY" -m dynamo.frontend --http-port "$PORT" --router-mode "$ROUTER" --discovery-backend file
run scrape -- "$PY" scripts/vendors/dynamo/scrape.py --every-s "$EVERY" --out "$OUT" \
  "frontend=http://127.0.0.1:$PORT/metrics" "gpu0=http://127.0.0.1:$((PORT + 1))/metrics" \
  "gpu1=http://127.0.0.1:$((PORT + 2))/metrics"
echo "[launch] layout=$LAYOUT router=$ROUTER port=$PORT metrics=$OUT discovery=$DYN_FILE_KV"
stop() {
  trap - TERM INT
  kill "${PIDS[@]}" 2>/dev/null; sleep 2; kill -9 "${PIDS[@]}" 2>/dev/null
  rm -rf "$DYN_FILE_KV"
}
trap 'stop; exit 143' TERM INT
# poll (not `wait -n`: works in any bash): the first child that is gone stops everything
while :; do
  for i in "${!PIDS[@]}"; do
    if ! kill -0 "${PIDS[$i]}" 2>/dev/null; then
      wait "${PIDS[$i]}"; rc=$?
      echo "[launch] ${ROLES[$i]} exited (rc=$rc): stopping the frontend and the workers"
      stop
      exit 1
    fi
  done
  sleep 2
done

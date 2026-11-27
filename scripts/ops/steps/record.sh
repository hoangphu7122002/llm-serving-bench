#!/usr/bin/env bash
# record — which code and which SGLang did this run use, and does it know the flags we pass?
# Run alone:  PLAN=backends SESSION_DIR=results/runs/x_session<N>_<plan> bash scripts/ops/steps/record.sh        (on the Studio)
# Inputs:   the checkout, the staged venv ($ENGINE_PYTHON, default from stage_env.sh), the GPU.
# Outputs:  $SESSION_DIR/{git-log.txt, nvidia-smi.txt (+ topo -m), sglang-help.txt}
#           TensorRT-LLM plans (VALIDATE_ENGINE of kind trtllm, note 22): trtllm-help.txt + trtllm-versions.txt instead
#           of sglang-help.txt, from that engine's venv. Dynamo plans (kind dynamo, plan dynamo-a100): dynamo-versions.txt +
#           dynamo-{frontend,vllm}-help.txt and the launcher's flags. vLLM plans (kind vllm): vllm-versions.txt (vllm,
#           torch, lmcache) + vllm-help.txt (`vllm serve --help=all`); the offload / pool-cap / prefix-cache flags the plan
#           passes must be in it, and an LMCache plan needs `import lmcache` to work (plans l40s-box-vllm-offload-*).
#           Every other plan records SGLang exactly as before.
# Read it:  sglang-help.txt = the engine's own flag list for this version. The step fails in seconds if a flag the
#           run uses is missing (cheaper than discovering it after the probe). Skipped when DRY=1 (plan dry_skip).
source "$(dirname "$0")/_lib.sh"; begin record
{ git log -1 2>/dev/null || echo "commit ${BENCH_GIT_COMMIT:-unknown} (dirty=${BENCH_GIT_DIRTY:-?}, no .git here)"; } \
  | tee "$SESSION_DIR/git-log.txt"
KIND=sglang
if [ -n "${VALIDATE_ENGINE:-}" ] && [ "$(steps engine-kind "$VALIDATE_ENGINE")" = trtllm ]; then KIND=trtllm; fi
if [ -n "${VALIDATE_ENGINE:-}" ] && [ "$(steps engine-kind "$VALIDATE_ENGINE")" = dynamo ]; then KIND=dynamo; fi
if [ -n "${VALIDATE_ENGINE:-}" ] && [ "$(steps engine-kind "$VALIDATE_ENGINE")" = vllm ]; then KIND=vllm; fi
engine_python "$KIND"
nvidia-smi | tee "$SESSION_DIR/nvidia-smi.txt"
# several GPUs (plans two-l4-*): how they are linked (PCIe / NVLink, P2P) — what tensor parallel all-reduce gets
nvidia-smi topo -m 2>&1 | tee -a "$SESSION_DIR/nvidia-smi.txt" || true
if [ "$KIND" = trtllm ]; then
  "$ENGINE_PYTHON" -c "import importlib.metadata as m; print('tensorrt_llm', m.version('tensorrt_llm'), 'torch', m.version('torch'))" \
    | tee "$SESSION_DIR/trtllm-versions.txt" || true
  # the import itself (MPI libs, CUDA runtime vs driver) is the first thing that breaks on a new machine
  "$ENGINE_PYTHON" -c "import tensorrt_llm, torch; print('import ok', tensorrt_llm.__version__, torch.version.cuda, torch.cuda.get_device_name(0))" \
    2>&1 | tail -5 | tee -a "$SESSION_DIR/trtllm-versions.txt"
  "$ENGINE_PYTHON" -m tensorrt_llm.commands.serve serve --help >"$SESSION_DIR/trtllm-help.txt" 2>&1 || true
  [ -s "$SESSION_DIR/trtllm-help.txt" ] || { echo "no trtllm-serve --help output"; exit 1; }
  for flag in max_num_tokens max_batch_size max_seq_len served_model_name extra_llm_api_options; do
    grep -q -- "--$flag" "$SESSION_DIR/trtllm-help.txt" || { echo "flag --$flag missing in this trtllm-serve"; exit 1; }
  done
  finish_step
  exit 0
fi
if [ "$KIND" = dynamo ]; then  # plan dynamo-a100: versions + the flags src/ops/dynamo/launch.sh passes
  "$ENGINE_PYTHON" -c "import importlib.metadata as m; print(*[f'{p} {m.version(p)}' for p in ('ai-dynamo', 'vllm', 'nixl', 'torch')])" \
    2>&1 | tee "$SESSION_DIR/dynamo-versions.txt" || true
  "$ENGINE_PYTHON" -m dynamo.frontend --help >"$SESSION_DIR/dynamo-frontend-help.txt" 2>&1 || true
  "$ENGINE_PYTHON" -m dynamo.vllm --help >"$SESSION_DIR/dynamo-vllm-help.txt" 2>&1 || true
  for flag in http-port router-mode discovery-backend; do
    grep -q -- "--$flag" "$SESSION_DIR/dynamo-frontend-help.txt" || { echo "flag --$flag missing in dynamo.frontend"; exit 1; }
  done
  for flag in disaggregation-mode kv-transfer-config kv-events-config served-model-name block-size max-num-batched-tokens \
    gpu-memory-utilization max-model-len; do
    grep -q -- "--$flag" "$SESSION_DIR/dynamo-vllm-help.txt" || { echo "flag --$flag missing in dynamo.vllm"; exit 1; }
  done
  finish_step
  exit 0
fi
if [ "$KIND" = vllm ]; then  # vLLM plans: versions (LMCache must not have moved vllm / torch) + the flags we pass
  "$ENGINE_PYTHON" -c "import importlib.metadata as m
for p in ('vllm', 'torch', 'lmcache'):
    try: print(p, m.version(p))
    except m.PackageNotFoundError: print(p, '-')" 2>&1 | tee "$SESSION_DIR/vllm-versions.txt" || true
  # grouped help since vLLM 0.10: --help=all lists every flag; the deprecated module entrypoint as a fallback
  { "$(dirname "$ENGINE_PYTHON")/vllm" serve --help=all 2>/dev/null \
    || "$ENGINE_PYTHON" -m vllm.entrypoints.openai.api_server --help=all; } >"$SESSION_DIR/vllm-help.txt" 2>&1 || true
  VFLAGS=""
  case "${VALIDATE_ENGINE_ARGS:-}" in *kv-offloading-size*) VFLAGS="$VFLAGS kv-offloading-size kv-offloading-backend" ;; esac
  case "${VALIDATE_ENGINE_ARGS:-}" in *num-gpu-blocks-override*) VFLAGS="$VFLAGS num-gpu-blocks-override" ;; esac
  case "${VALIDATE_ENGINE_ARGS:-}" in *no-enable-prefix-caching*) VFLAGS="$VFLAGS no-enable-prefix-caching" ;; esac
  if grep -q -- "--max-num-batched-tokens" "$SESSION_DIR/vllm-help.txt"; then
    for flag in $VFLAGS; do
      grep -q -- "--$flag" "$SESSION_DIR/vllm-help.txt" || { echo "flag --$flag missing in this vllm"; exit 1; }
    done
  elif [ -n "$VFLAGS" ]; then
    log "WARNING: vllm-help.txt is not a full flag list; flags$VFLAGS not checked (the engine start will say)"
  fi
  # the LMCache arm (plan l40s-box-vllm-offload-lmcache): stop in seconds, not after a 10 min engine start
  case "${VALIDATE_ENGINE_ARGS:-}" in *'"lmcache"'*)
    "$ENGINE_PYTHON" -c "import lmcache" \
      || { echo "lmcache is not importable in the vLLM venv: make box ARGS=\"setup --engine lmcache\""; exit 1; } ;;
  esac
  finish_step
  exit 0
fi
"$ENGINE_PYTHON" -m sglang.launch_server --help >"$SESSION_DIR/sglang-help.txt" 2>&1 || true
[ -s "$SESSION_DIR/sglang-help.txt" ] || { echo "no sglang --help output"; exit 1; }
FLAGS="attention-backend sampling-backend kv-cache-dtype mem-fraction-static chunked-prefill-size"
# an embedding sidecar (VALIDATE_SIDECAR, note 26) adds its own flags (scripts/ops/plan_steps.py SIDECAR_EMBED_FLAGS)
[ -n "${VALIDATE_SIDECAR:-}" ] && FLAGS="$FLAGS is-embedding disable-radix-cache context-length"
# a VLM sidecar too (SIDECAR_VLM_FLAGS; plans one-l4-embed-vlm-sidecar*)
case "${VALIDATE_SIDECAR:-}" in *'"vlm"'*) FLAGS="$FLAGS mm-attention-backend max-running-requests" ;; esac
# HiCache (plan one-l4-hicache-64, note 20 §5): the host-pool flags the plan passes, and the cache report that reads prefix_hit
case "${VALIDATE_ENGINE_ARGS:-}" in *enable-cache-report*) FLAGS="$FLAGS enable-cache-report" ;; esac
# the replicas' /metrics (VALIDATE_REPLICAS metrics_every_s, plan l40s-box-routing)
case "${VALIDATE_ENGINE_ARGS:-}" in *enable-metrics*) FLAGS="$FLAGS enable-metrics" ;; esac
case "${VALIDATE_ENGINE_ARGS:-}" in *enable-hierarchical-cache*) FLAGS="$FLAGS enable-hierarchical-cache hicache-size hicache-write-policy" ;; esac
# a capped GPU KV pool (plans l40s-box-hicache-*: the host / GPU pool ratio of the L4 runs inside the box's RAM)
case "${VALIDATE_ENGINE_ARGS:-}" in *max-total-tokens*) FLAGS="$FLAGS max-total-tokens" ;; esac
# a VLM pool on SGLang (VALIDATE_WORKLOAD with images, plan one-l4-vlm-capacity-sglang, note 28)
if [ -n "${VALIDATE_WORKLOAD:-}" ] && [ -z "${VALIDATE_ENGINE:-}" ]; then
  FLAGS="$FLAGS mm-attention-backend max-running-requests context-length"
fi
# the embedding capacity probe on SGLang (PROBE_MODE embedding, plan one-l4-embed-capacity-sglang, note 29)
if [ "${PROBE_MODE:-}" = embedding ] && [ "${PROBE_ENGINE:-sglang}" = sglang ]; then
  FLAGS="$FLAGS is-embedding disable-radix-cache context-length max-running-requests max-prefill-tokens"
fi
# the TP=2 all-reduce arms (plan l40s-box-tp2-pcie: one variant passes --disable-custom-all-reduce)
case "${VALIDATE_ENGINE_ARGS:-}${DYNAMO_VARIANTS:-}" in *disable-custom-all-reduce*) FLAGS="$FLAGS tp-size disable-custom-all-reduce" ;; esac
# the prefix-cache arms (plans l40s-box-prefix-sglang-*: one variant passes --disable-radix-cache)
case "${VALIDATE_ENGINE_ARGS:-}${DYNAMO_VARIANTS:-}" in *disable-radix-cache*) FLAGS="$FLAGS disable-radix-cache" ;; esac
for flag in $FLAGS; do
  grep -q -- "--$flag" "$SESSION_DIR/sglang-help.txt" || { echo "flag --$flag missing in this sglang"; exit 1; }
done
# a bf16 KV arm (plan l40s-box-kv-dtype): this sglang must list bf16 among the --kv-cache-dtype choices
case "${VALIDATE_ENGINE_ARGS:-}${DYNAMO_VARIANTS:-}" in *'"kv-cache-dtype": "bf16"'*)
  grep -Eq -- '--kv-cache-dtype \{[^}]*bf16' "$SESSION_DIR/sglang-help.txt" \
    || { echo "--kv-cache-dtype has no bf16 choice in this sglang"; exit 1; } ;;
esac
# SGLang's own router (an arm "router": "sglang", plan l40s-box-routing): installed? its flags? Not installed = that arm
# is skipped by dynamo-matrix (not a failure); installed without the flags measure/replicas.py passes = stop now
case "${DYNAMO_VARIANTS:-}${VALIDATE_REPLICAS:-}" in *'"router": "sglang"'*)
  if "$ENGINE_PYTHON" -c "import importlib.metadata as m, sglang_router; print('sglang-router', m.version('sglang-router'))" \
    >"$SESSION_DIR/sglang-router.txt" 2>&1; then
    "$ENGINE_PYTHON" -m sglang_router.launch_router --help >>"$SESSION_DIR/sglang-router.txt" 2>&1 || true
    for word in worker-urls policy cache_aware host port; do
      grep -q -- "$word" "$SESSION_DIR/sglang-router.txt" || { echo "sglang_router.launch_router --help: no $word"; exit 1; }
    done
  else
    echo "sglang_router not importable in the SGLang venv: arm sglang-ca will be skipped" | tee -a "$SESSION_DIR/sglang-router.txt"
  fi ;;
esac
finish_step

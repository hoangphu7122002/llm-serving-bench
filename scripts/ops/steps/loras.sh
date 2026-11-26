#!/usr/bin/env bash
# loras — make sure the random LoRA adapters a LoRA plan serves exist on this machine (idempotent, seconds).
# Run alone:  PLAN=lora-r16-n16-zipf SESSION_DIR=results/runs/x_session<N>_<plan> bash scripts/ops/steps/loras.sh
# Inputs:   VALIDATE_LORA and / or LORA_PREFLIGHT ('{"rank": R, "n": N, …}') · LORA_ROOT (default ~/loras) ·
#           the bf16 base's config.json ($MODEL_DIR/qwen3-4b-instruct-2507: shapes only, same for the FP8 checkpoint)
#           · scripts/data/make_random_lora.py --count (run with the engine venv's python: torch + safetensors).
# Outputs:  $LORA_ROOT/r<R>/a0 … a<N-1> (PEFT: adapter_config.json + adapter_model.safetensors; existing ones kept)
#           · $SESSION_DIR/loras.txt (rank, count, dir per spec).
# Read it:  random weights = the same compute as trained adapters (answers change, speed is what we measure).
#           Size per adapter ≈ rank × 1.5 MB (r16 24 MB, r64 94 MB). Dry run: no torch → nothing is written but loras.txt.
source "$(dirname "$0")/_lib.sh"; begin loras
ENGINE_KIND=sglang  # the venv that runs make_random_lora.py: the plan's engine (a vLLM-only session stages one venv)
[ -n "${VALIDATE_ENGINE:-}" ] && ENGINE_KIND="$(steps engine-kind "$VALIDATE_ENGINE")"
engine_python "$ENGINE_KIND"
: >"$SESSION_DIR/loras.txt"
for spec in "${VALIDATE_LORA:-}" "${LORA_PREFLIGHT:-}"; do
  [ -n "$spec" ] || continue
  read -r RANK N MODEL <<<"$(steps lora-spec "$spec")"
  if [ "$DRY" = 1 ]; then
    log "DRY: adapters r$RANK × $N not made (no torch here)"
  else
    log "adapters r$RANK × $N under $LORA_ROOT/r$RANK (shapes from $MODEL)"
    "$ENGINE_PYTHON" scripts/data/make_random_lora.py --model-dir "$MODEL" --rank "$RANK" --count "$N" \
      --out-root "$LORA_ROOT/r$RANK"
  fi
  echo "r$RANK n$N $LORA_ROOT/r$RANK" >>"$SESSION_DIR/loras.txt"
done
finish_step

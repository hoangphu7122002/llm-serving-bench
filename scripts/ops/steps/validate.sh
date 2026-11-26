#!/usr/bin/env bash
# validate — does the predicted number of users really hold the SLO in a closed loop with real think time?
# Run alone:  PLAN=<plan> SESSION_DIR=results/runs/x_session<N>_<plan> bash scripts/ops/steps/validate.sh   (GPU: ~15–18 min)
# Inputs:   U = Little's-law users (standard tier) from the capacity step: backends → best.txt names the config
#           ($SESSION_DIR/<best>/capacity.json, configs/<best>.yaml); quant-cache → capacity-best/capacity.json +
#           configs/capacity-best.yaml. Plan param VALIDATE_FROM: best-txt | capacity-best | <earlier run dir>
#           (validate-u: that run's capacity-best + best.env). VALIDATE_USERS=300,375,450: those levels instead of U.
#           VALIDATE_ENGINE_ARGS='{"chunked-prefill-size": 256}': flags merged over that config (JSON).
#           VALIDATE_ENGINE=vllm-default: another engine preset (configs/engines/): replaces the config's engine AND its
#           flags (VALIDATE_ENGINE_ARGS are then that engine's own), stages that engine's venv (stage_env.sh
#           ENGINE=<kind>; setup: ENGINE=vllm SLIM=1 bash scripts/vendors/lightning/setup_studio.sh); a dry run keeps
#           the fake engine.
#           VALIDATE_SEARCH='{"start": 1350, "max_users": 4096, "rel_tol": 0.05, "tiers": ["standard", "relaxed"],
#           "known": {"450": {...}}, "confirm": true}' (plans capacity-*): find the MAX U instead of fixed levels (ramp from
#           start, bisect), see scripts/ops/plan_steps.py search_settings. Stops cleanly before SESSION_DEADLINE − margin_s
#           (status ok-partial + bracket in metadata.json). Plans leave VALIDATE_USERS out (the two are exclusive).
#           VALIDATE_REPEATS='{"levels": [260, 560], "seeds": [1, 2, 3]}' (plans final-l4-*): those levels (ascending, one
#           engine start), each once per seed (another request stream of the same load) → levels/rep<seed>_U=<n>.*;
#           the report shows mean ± sd per level and tier (error bars). Deadline-aware like the search (ok-partial).
#           Exclusive with VALIDATE_USERS / VALIDATE_SEARCH; see scripts/ops/plan_steps.py repeat_settings.
#           LoRA (plans lora-*): VALIDATE_LORA='{"rank": 16, "n": 16, "dist": "zipf", "s": 1.0}' serves adapters
#           $LORA_ROOT/r<rank>/a<i> and gives each user one; LORA_BASE_FROM=<preflight plan> reads that plan's
#           lora-base.json in this session (same SESSION_ID) and runs on its base (bf16 when FP8 + LoRA failed);
#           VALIDATE_IF_FALLBACK=1 (the preflight plan's own no-LoRA baseline): measure only on a fallback base.
#           With VALIDATE_ENGINE=vllm-default the adapters go to vLLM: --lora-modules, --max-loras, --max-cpu-loras and the
#           request's `model` = the adapter name (experiment lora.style "model"), see scripts/ops/plan_steps.py lora_settings.
#           Several GPUs (plans two-l4-*, G3): VALIDATE_REPLICAS='{"n": 2, "policy": "least_loaded"}' runs n copies of
#           the engine, one per GPU (CUDA_VISIBLE_DEVICES), behind the replica router (cli.route; policies
#           round_robin | least_loaded | length_aware | prefix_hash); the load generator talks to the router.
#           Tensor parallel needs nothing new: VALIDATE_ENGINE_ARGS='{"tp-size": 2, …}'. Logs:
#           validate/replica<i>.server.log, router.server.log, requests.router.jsonl. See docs/notes/16.
#           VALIDATE_WORKERS=4: the load generator runs the users in 4 processes (user i → process i % 4; same users,
#           same window, outputs merged; level json "workers"). Default unset = one process, as every earlier run.
#           For a busy container (4 x L4: 4 engines + router + client), note 16 §9.4. The dry run uses it too.
#           VALIDATE_WARMUP_S=1200: seconds of load before EACH level's measured window (default: the reused config's
#           30 s). For caches that fill slowly (plans one-l4-hicache-*, note 20 §3e); the dry run sets it to 0.2.
#           VALIDATE_MODEL=qwen3-30b-a3b-fp8 (plans moe-l4-*, note 23): a configs/models.yaml key replacing the reused
#           config's model; the flags stay (add "tp-size": 2 via VALIDATE_ENGINE_ARGS). Download it first (modal setup).
#           VALIDATE_SIDECAR='{"model": "qwen3-embedding-0.6b", "mem_fraction": 0.12, "rate_per_s": 0.2, "input_tokens": 512}'
#           (plans one-l4-embed-sidecar*, note 26; one object or a list): another model on the SAME GPU (SGLang
#           --is-embedding), started by cli.run BEFORE the LLM engine and stopped after it (validate/sidecar<i>.server.log);
#           during every level an open-loop Poisson load calls it → levels/sidecar/<stem>.embed.json (n, p50/p95/p99 ms, verdict
#           vs 100 ms p95). Needs the LLM's "mem-fraction-static" in VALIDATE_ENGINE_ARGS (Π(1 − fraction) >= 0.12, plan_steps
#           sidecar_settings). Dry run: the fake engine answers /v1/embeddings. Kind "vlm" (plans one-l4-embed-vlm-sidecar*):
#           a vision LLM; Poisson streamed chat requests with one synthetic image → levels/sidecar/<stem>.vlm.json
#           (TTFT / TPOT p50/p95, attainment vs TTFT <= 2 s and TPOT <= 50 ms, verdict at >= 0.90).
#           VALIDATE_WORKLOAD=workloads/specs/vlm-images.yaml (plans one-l4-vlm-capacity-*, note 28): a workload spec
#           replacing the reused config's; class `vlm` = the users themselves send image requests (one synthetic
#           image + text each, SLO TTFT x2 like rag / code). A dry run fixes its think time at 0.2 s (dry-workload).
#           VALIDATE_SEARCH "below_start": false: a failing `start` ends the search at 0 (no probe of U = 1).
#           VALIDATE_TELEMETRY=1 (or JSON {"interval_s": 1, "noise_gate": true, "idle_util_max_pct": 5, "idle_s": 5}; plan
#           gpu-optimization 0.5 / 0.9 / 0.10): per-second nvidia-smi (clocks, power, throttle reasons) → levels/smi_U=*.parquet,
#           engine + client CPU / RSS + client lag per second → levels/host_U=*.parquet, level json "telemetry"; noise gate
#           (GPU idle 5 s before the engine starts, model / UUID / throttle before and after) → noise.jsonl, metadata.json
#           "noise" {label clean | noisy | unchecked}. Unset = nothing changes. Without nvidia-smi (dry run): "unchecked".
#           VALIDATE_DIR=validate-agg-kv (plan dynamo-a100, step dynamo-matrix): run dir + config name of this run instead of
#           validate/ + configs/validation.yaml (one per variant). A topo.json without NVLink (step topo) skips the validation.
# Outputs:  configs/validation.yaml · $SESSION_DIR/validate/{summary.parquet, levels/U=<U>.json, …}
# Read it:  fixed levels (one engine start), users start mid-think (stationary_start). levels/U=<U>.json "attainment" per tier:
#           standard ≥ 0.90 → the prediction holds; clearly lower → the open question for the report (think-time model
#           or Little's assumptions). Skipped (not marked done) when SESSION_DEADLINE leaves < ~15 (backends) / ~18
#           (quant-cache) min + margin; dry run: VALIDATION_MEASURE_S / VALIDATION_MAX_U shrink it.
#           The log names the LoRA base ("LoRA base: …") and why a run was skipped.
source "$(dirname "$0")/_lib.sh"; begin validate
if ! steps time-left --step validate; then log "validation skipped (time)"; exit 0; fi
BASE_FILE=""
if [ -n "${LORA_BASE_FROM:-}" ]; then
  BASE_FILE="$(lora_verdict_file)"
  if [ -n "$BASE_FILE" ] && [ -f "$BASE_FILE" ]; then
    eval "$(steps lora-base "$BASE_FILE")"
    log "LoRA base: $LORA_BASE (fallback=$LORA_FALLBACK) from $BASE_FILE"
    if [ -n "${LORA_USERS:-}" ]; then VALIDATE_USERS="$LORA_USERS"; log "LoRA base sets U = $LORA_USERS"; fi
    if [ "$LORA_BASE" = none ]; then log "no base served LoRA in the preflight: validation skipped"; exit 0; fi
    if [ "${VALIDATE_IF_FALLBACK:-0}" = 1 ] && [ "$LORA_FALLBACK" = 0 ]; then
      log "FP8 serves LoRA: no extra no-LoRA baseline needed (#4e reused)"; finish_step; exit 0
    fi
  else
    BASE_FILE=""
    if [ "${VALIDATE_IF_FALLBACK:-0}" = 1 ]; then log "no LoRA preflight verdict: baseline skipped"; exit 0; fi
    log "WARNING: no LoRA preflight verdict (plan $LORA_BASE_FROM, id $SESSION_ID): LoRA base = the config's own (FP8)"
  fi
fi
# VALIDATE_DIR (plan dynamo-a100, step dynamo-matrix: one run dir per variant): $SESSION_DIR/<VALIDATE_DIR> + configs/<VALIDATE_DIR>.yaml
VDIR="${VALIDATE_DIR:-validate}"
VCFG="$SESSION_DIR/configs/validation.yaml"
[ "$VDIR" = validate ] || VCFG="$SESSION_DIR/configs/$VDIR.yaml"
# a topo step ran first (plan dynamo-a100): no NVLink between GPU0 and GPU1 (or unknown) → skip, nothing is measured
if [ -f "$SESSION_DIR/topo.json" ] && ! steps topo-ok "$SESSION_DIR/topo.json"; then
  log "no NVLink (topo.json): validation skipped"; exit 1
fi
# a smoke step ran first (plan trtllm-l4-screen, note 22): nothing started → skip; FP8 failed → its bf16 fallback base
if [ -z "$BASE_FILE" ] && [ -f "$SESSION_DIR/smoke.json" ]; then
  if ! steps smoke-ok "$SESSION_DIR/smoke.json"; then log "smoke failed (smoke.json): validation skipped"; exit 0; fi
  BASE_FILE="$SESSION_DIR/smoke.json"
  log "smoke base: $(cat "$BASE_FILE" | tr -d '\n' | cut -c1-200)"
fi
load_env
ENGINE_KIND=sglang
[ -n "${VALIDATE_ENGINE:-}" ] && ENGINE_KIND="$(steps engine-kind "$VALIDATE_ENGINE")"
engine_python "$ENGINE_KIND"
validate_source
WORKLOAD="${VALIDATE_WORKLOAD:-}"
if [ -n "$WORKLOAD" ] && [ "$DRY" = 1 ]; then  # the fake engine: same classes, think time 0.2 s (a 1 s window)
  WORKLOAD="$(steps dry-workload "$WORKLOAD" --out "$SESSION_DIR/configs/workload.dry.yaml")"
fi
ENGINE_FLAG=""
if [ -n "${VALIDATE_ENGINE:-}" ]; then
  if [ "$DRY" = 1 ]; then log "DRY: the fake engine stands in for $VALIDATE_ENGINE"; else ENGINE_FLAG="$VALIDATE_ENGINE"; fi
fi
steps validate --capacity-json "$SRC/$BEST/capacity.json" \
  --experiment "$SRC/configs/$BEST.yaml" --out "$VCFG" \
  ${VALIDATION_MEASURE_S:+--measure-s "$VALIDATION_MEASURE_S"} ${VALIDATION_MAX_U:+--max-users "$VALIDATION_MAX_U"} \
  ${VALIDATE_USERS:+--users "$VALIDATE_USERS"} ${VALIDATE_ENGINE_ARGS:+--engine-args "$VALIDATE_ENGINE_ARGS"} \
  ${ENGINE_FLAG:+--engine "$ENGINE_FLAG"} ${VALIDATE_SEARCH:+--search "$VALIDATE_SEARCH"} \
  ${VALIDATE_REPEATS:+--repeats "$VALIDATE_REPEATS"} ${VALIDATE_REPLICAS:+--replicas "$VALIDATE_REPLICAS"} \
  ${VALIDATE_WARMUP_S:+--warmup-s "$VALIDATE_WARMUP_S"} ${VALIDATE_WORKERS:+--workers "$VALIDATE_WORKERS"} ${VALIDATE_MODEL:+--model "$VALIDATE_MODEL"} \
  ${VALIDATE_SIDECAR:+--sidecar "$VALIDATE_SIDECAR"} ${WORKLOAD:+--workload "$WORKLOAD"} \
  ${VALIDATE_TELEMETRY:+--telemetry "$VALIDATE_TELEMETRY"} \
  ${VALIDATE_LORA:+--lora "$VALIDATE_LORA" --lora-root "$LORA_ROOT" --lora-kind "$ENGINE_KIND"} ${BASE_FILE:+--base "$BASE_FILE"}
export BENCH_DEADLINE_MARGIN_S="${PLAN_MARGIN_S:-600}"  # VALIDATE_SEARCH starts no level later than SESSION_DEADLINE - this
cli run "$VCFG" --run-dir "$SESSION_DIR/$VDIR"
finish_step

#!/usr/bin/env bash
# cache (F9 + F25) — what do the radix prefix cache and HiCache buy at the same number of users?
# Run alone:  PLAN=quant-cache SESSION_DIR=results/runs/x_session<N>_<plan> bash scripts/ops/steps/cache.sh   (GPU: ~17 min per run, 3 runs)
# Inputs:   configs/capacity-best.yaml (winner flags + weights), capacity-best/capacity.json (standard U; missing →
#           session 3's 214), $CACHE_ON_TEMPLATE / $CACHE_OFF_TEMPLATE, preflight.json (HiCache run only if it started).
# Outputs:  configs/cache-{on,off,hicache}.yaml · $SESSION_DIR/cache-{on,off,hicache}/{levels/U=<U>.json, summary.parquet, …}
# Read it:  three fixed steady-state levels at the same U with the real think time (5 min warm-up, 600 s window):
#           radix on (default) · off (disable-radix-cache) · HiCache (enable-hierarchical-cache, hicache-size 8).
#           levels/U=<U>.json: attainment and prefix_hit (share of prompt tokens served from cache); TTFT p50 / p90
#           are in report.md. A failed run does not stop the others (exit 1 at the end, step not done); a run
#           that no longer fits before the deadline is skipped (step not done: a resume runs it).
source "$(dirname "$0")/_lib.sh"; begin cache
load_env
engine_python
steps cache-configs --best-exp "$SESSION_DIR/configs/capacity-best.yaml" \
  --capacity-json "$SESSION_DIR/capacity-best/capacity.json" --on "$CACHE_ON_TEMPLATE" --off "$CACHE_OFF_TEMPLATE" \
  --preflight "$SESSION_DIR/preflight.json" --out "$SESSION_DIR/configs" --measure-s "${CACHE_MEASURE_S:-600}" \
  ${CACHE_MAX_U:+--max-users "$CACHE_MAX_U"}
RC=0; SKIPPED=0
for run in on off hicache; do
  cfg="$SESSION_DIR/configs/cache-$run.yaml"
  if [ ! -f "$cfg" ]; then log "cache-$run: no config (HiCache failed the preflight)"; continue; fi
  if [ -f "$SESSION_DIR/cache-$run/summary.parquet" ]; then log "cache-$run: already measured"; continue; fi
  if ! steps time-left --step cache-run; then log "cache-$run skipped (time)"; SKIPPED=1; continue; fi
  cli run "$cfg" --run-dir "$SESSION_DIR/cache-$run" || { log "WARNING: cache-$run failed"; RC=1; cleanup_engines; }
done
[ "$RC" -eq 0 ] || exit "$RC"
[ "$SKIPPED" -eq 0 ] || exit 0
finish_step

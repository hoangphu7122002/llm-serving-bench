"""Python helpers of the plan steps (scripts/ops/steps/*.sh), for every plan in configs/plans/.

Merge of the former scripts/session_steps.py (plan backends) and scripts/session4_steps.py (plan quant-cache).
Same helpers, same logic; only the names that collided got a suffix. One command line:

  backends     configs    --winner W --probe-exp P --template T --out DIR   → capacity-best*, f7, env
               quality-f7 --f7 DIR/f7.json --out DIR [--n-prompts N]        → quality.json
               fp8-ok     DIR/quality.json                                   exit 0 ok, 1 no, 2 unreadable
               validate   --capacity-json C --experiment E --out FILE        one run at the predicted U
                          [--replicas JSON]  (plans two-l4-*: n engines, one per GPU, behind the router)
  quant-cache  preflight · quality · gate · probe-config · allowed · best-config · cache-configs · deadline
  quality-vllm quality-check · label-kind · reuse --skip · quality --only    (another engine's quality)
  lora-*       lora-preflight · lora-base FILE · lora-spec JSON   (FP8 + LoRA preflight, bf16 fallback)
  dry run      dry-configs --out DIR   fake-engine experiments (every plan's params) as shell exports
               dry-workload SPEC --out FILE   VALIDATE_WORKLOAD with a fixed short think time (note 28)
  engine       engine-kind PRESET                 → sglang | vllm | trtllm | dynamo (which venv to stage)
  smoke        smoke --engine P --models a,b --out DIR [--max-tpot-s S] · smoke-ok FILE   (trtllm-*, note 22)
  topo         topo --topo T --nvlink N [--probe P] --out FILE · topo-ok FILE   (dynamo-a100: NVLink gate)
  matrix       matrix-variants SPEC --base-args JSON [--base-replicas JSON] → name + engine args + model
               (+ replicas) per variant (dynamo-matrix)
  best case    best-case-engines SPEC_JSON               → "<name> <kind>" per entry of BEST_CASE
  side channel side-channel-engines SPEC_JSON            → "<name> <kind>" per entry of SIDE_CHANNEL
  both         time-left --step NAME [--plan P]   exit 1 = skip; estimates + margin are per plan, P = $PLAN
  resume       resume-init --session-dir D --launch-id L --hours H --steps S   (run_plan.sh, BENCH_RESUME=1:
               Modal restarted the launch after a preemption → deadline from the FIRST start, ok steps skip)

Run: PYTHONPATH=src python scripts/ops/plan_steps.py <command> --help
Outputs per command: see the step header that calls it (scripts/ops/steps/<step>.sh).
Every GPU helper fails soft.
The pure builders are importable and unit-tested (tests/unit/scripts/test_plan_steps.py); engines are only
started by `quality-f7`, `preflight` and `quality`.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
import time
from pathlib import Path

import yaml

# =====================================================================================================
# plan backends (was GPU session 3, scripts/session_steps.py)
# =====================================================================================================
F7_MEM_FRACTION = 0.42  # two engines share one 24 GB L4
# noise floor = bf16 vs a harmless bf16 variant: same weights, the other attention kernel (different float
# summation order). Re-querying the same deterministic engine gives KL 0, so any change "failed" (run #3b).
NOISE_ATTENTION = {"flashinfer": "triton", "triton": "flashinfer"}
FP8_MODEL = "qwen3-4b-fp8"
FP8_KV_FLAGS = {"kv-cache-dtype": "fp8_e4m3"}  # verified against `launch_server --help` at session start
VALIDATION_MEASURE_S = 900  # ~15 min with the real think time
BACKENDS_STEP_MIN = {"capacity-best-fp8": 25, "validate": 15}  # from the GPU3 time budget (2 h 15 cap)
BACKENDS_MARGIN_MIN = 5  # copy results back + stop the Studio


def winner_args(winner: dict, probe_exp: dict) -> tuple[dict, dict]:
    """(engine_args, env) of the winning variant, from the probe experiment that defined it."""
    variants = probe_exp["variants"]
    if winner["variant"] not in variants:
        raise KeyError(f"winner {winner['variant']!r} is not a variant of the probe experiment")
    args = dict(variants[winner["variant"]] or {})
    env = {k: str(v) for k, v in (args.pop("_env", None) or {}).items()}
    return {**probe_exp.get("engine_args", {}), **args}, env


def build_configs(winner: dict, probe_exp: dict, template: dict) -> dict[str, dict]:
    """Capacity experiments for the best config (bf16 and FP8) and the F7 quality-check engines."""
    args, env = winner_args(winner, probe_exp)
    bf16 = {**template, "name": "g3-capacity-best", "engine_args": args}
    fp8 = {
        **template,
        "name": "g3-capacity-best-fp8",
        "model": FP8_MODEL,
        "engine_args": {**args, **FP8_KV_FLAGS},
    }
    fp8.pop("model_path", None)
    # a template with a literal model_path (tests, dry run) has no FP8 sibling: both engines use it
    ref_model = (
        {"model_path": template["model_path"]} if "model_path" in template else {"model": template["model"]}
    )
    cand_model = ref_model if "model_path" in template else {"model": FP8_MODEL}
    # F7 compares the model's answers, not speed: drop speculative decoding (lossless in theory), whose draft
    # model does not fit next to the target at 0.42 of an L4 (run #3b: eagle3 winner → OOM, FP8 never ran)
    plain = {k: v for k, v in args.items() if not k.startswith("speculative-")}
    f7 = {
        "model_ref": ref_model,
        "model_cand": cand_model,
        "engine": template["engine"],  # preset name or inline dict (the fake engine in the dry run)
        "mem_fraction_static": F7_MEM_FRACTION,
        "reference": {**plain, "mem-fraction-static": F7_MEM_FRACTION},
        "candidate": {**plain, **FP8_KV_FLAGS, "mem-fraction-static": F7_MEM_FRACTION},
        "noise": {
            **plain,
            "attention-backend": NOISE_ATTENTION.get(plain.get("attention-backend", "triton"), "flashinfer"),
            "mem-fraction-static": F7_MEM_FRACTION,
        },
        "env": env,
        "winner": winner["variant"],
    }
    return {"capacity-best": bf16, "capacity-best-fp8": fp8, "f7": f7, "env": env}


def env_lines(env: dict[str, str]) -> str:
    return "".join(f"export {k}={shlex.quote(v)}\n" for k, v in env.items())


def skip_reason(
    now: float, deadline: float | None, needs_min: float, margin_min: float = BACKENDS_MARGIN_MIN
) -> str | None:
    """Why a step must be skipped (not enough time before the session deadline), or None to run it."""
    if deadline is None:
        return None
    left_min = (deadline - now) / 60
    if left_min < needs_min + margin_min:
        return f"skipped: {max(left_min, 0):.0f} min left, needs ~{needs_min:g} (+{margin_min:g} margin)"
    return None


# ---- multi-LoRA (plans lora-*, GPU session #6) ----------------------------------------------------------
# GPU slots for adapters (`--max-loras-per-batch`, base-only requests count as one). 8 = SGLang's default:
# above the running batch at U 450 (p50 3, max 12) so Zipf traffic rarely waits for a slot; the pool costs
# k × rank × 1.5 MB (Qwen3-4B, q/k/v/o) = 0.19 GB at r16, 0.75 GB at r64 (≤ ~6 % of the KV pool); a swap
# (CPU → GPU copy of one adapter, 24 MB at r16) takes ms. 64 uniform adapters miss the 7 adapter slots
# ~90 % of the time → the swap / slot-wait case; Zipf (s = 1) keeps its head resident.
LORA_MAX_PER_BATCH = 8
LORA_PREFLIGHT_CHECKS = 4  # adapters asked one request each in the preflight (+ one base request)


# vLLM 0.30.0 (vllm/config/lora.py MaxLoRARanks): --max-lora-rank only takes these values.
VLLM_LORA_RANKS = (1, 8, 16, 32, 64, 128, 256, 320, 512)


def lora_engine_kind(experiment: dict, engine: str | None = None) -> str:
    """ "vllm" | "sglang": whose LoRA flags and request style an experiment needs. `engine` = VALIDATE_ENGINE
    (else the experiment's own preset name); an inline preset (the dry run's fake engine) counts as sglang."""
    preset = engine or experiment.get("engine") or "sglang-default"
    if isinstance(preset, dict):
        return "vllm" if preset.get("kind") == "vllm" else "sglang"
    return "vllm" if engine_kind(preset) == "vllm" else "sglang"


def lora_settings(spec: dict, root: str, kind: str = "sglang") -> tuple[dict, dict]:
    """(experiment `lora` key, engine flags) of a plan's VALIDATE_LORA {rank, n, dist, s, max_per_batch}.

    Adapters are a0 … a{n-1} under <root>/r<rank>/ (scripts/ops/steps/loras.sh makes them).
    SGLang: default slots = min(8, n + 1): n adapters + the base (canary requests) all fit when n is small.
    vLLM (`kind`, flags verified in v0.30.0, note 08): `--lora-modules a{i}=<path>` (each adapter is loaded at
    start), `--max-loras` GPU slots (default min(8, n): base-only requests take no slot), `--max-cpu-loras` =
    max(n, slots) (the LRU cache of adapters in CPU memory; its default = max-loras would reload adapters
    from disk on every miss), and the request names the adapter as its `model` (lora.style "model")."""
    rank, n = int(spec["rank"]), int(spec["n"])
    exp_key = {"n": n, "dist": spec.get("dist", "zipf"), "s": float(spec.get("s", 1.0))}
    paths = [f"a{i}={os.path.expanduser(root)}/r{rank}/a{i}" for i in range(n)]
    if kind == "vllm":
        if rank not in VLLM_LORA_RANKS:
            raise ValueError(f"vLLM --max-lora-rank must be one of {VLLM_LORA_RANKS}, got {rank}")
        k = int(spec.get("max_per_batch") or min(LORA_MAX_PER_BATCH, n))
        flags = {
            "enable-lora": True,
            "lora-modules": paths,
            "max-lora-rank": rank,
            "max-loras": k,
            "max-cpu-loras": max(n, k),
        }
        return {**exp_key, "style": "model"}, flags
    k = int(spec.get("max_per_batch") or min(LORA_MAX_PER_BATCH, n + 1))
    flags = {
        "enable-lora": True,
        "lora-paths": paths,
        "max-lora-rank": rank,
        "max-loras-per-batch": k,
    }
    return exp_key, flags


def lora_check_body(adapter: str, kind: str = "sglang") -> dict:
    """Extra chat-request fields that select `adapter` (preflight): SGLang `lora_path`, vLLM `model`."""
    return {"model": adapter} if kind == "vllm" else {"lora_path": adapter}


def apply_base(experiment: dict, base: dict | None) -> dict:
    """The experiment on another base: `_model` swaps the weights (not when a literal model_path is set: dry
    run, tests), `_users` is read by the validate step (lora_base_shell), other keys are engine flags merged
    over the experiment's, None removes one (the KV dtype)."""
    if not base:
        return experiment
    base = dict(base)
    model = base.pop("_model", None)
    base.pop("_users", None)
    out = {**experiment}
    if model and "model_path" not in experiment:
        out["model"] = model
    args = {**(experiment.get("engine_args") or {}), **base}
    out["engine_args"] = {k: v for k, v in args.items() if v is not None}
    return out


def lora_verdict(tried: dict[str, dict], bases: dict[str, dict]) -> dict:
    """lora-base.json: the first base (`bases` order) whose LoRA engine answered; fallback = not the first."""
    first = next(iter(bases), None)
    ok = next((name for name in bases if tried.get(name, {}).get("ok")), None)
    return {
        "base": ok,
        "fallback": ok is not None and ok != first,
        "overrides": bases[ok] if ok else None,
        "tried": tried,
    }


def lora_base_shell(verdict: dict) -> str:
    """lora-base.json as shell for the validate step: LORA_BASE (name | none), LORA_FALLBACK (0 | 1) and, when
    the base sets `_users` (bf16 holds ~214 standard users, U 450 would only measure overload), LORA_USERS."""
    base = verdict.get("base") or "none"
    out = f"LORA_BASE={shlex.quote(base)}\nLORA_FALLBACK={int(bool(verdict.get('fallback')))}"
    users = (verdict.get("overrides") or {}).get("_users")
    return f"{out}\nLORA_USERS={int(users)}" if users else out


SEARCH_KEYS = {"start", "max_users", "rel_tol", "tiers", "known", "confirm", "below_start"}


def search_settings(spec: dict, clamp: int | None = None) -> dict:
    """VALIDATE_SEARCH → the experiment's `search` keys (cli.run). Unset option = the CapacitySearch default.

      start / max_users / rel_tol   ramp: start, 2*start, ... up to max_users, then bisect until the gap is
                                    within rel_tol of the passing U (default 0.05)
      tiers    ["standard", "relaxed"]: only these SLO tiers are searched (default all). Skip "strict" when
               it already fails at `start`: a failing start makes the search probe U = 1, then bisect.
               Every tier's attainment is still recorded per level.
      known    {"450": {"strict": .., "standard": .., "relaxed": ..}}: levels measured in an EARLIER run (same
               config, same hardware): never measured again, listed as `reused_levels` in metadata.
      confirm    true: measure each final passing U once more (other seed), report whether it agrees.
      below_start  false: a failing `start` ends the tier at 0 (bracket fail = start) instead of probing U = 1
                 and bisecting below it (~10 min, note 16 §9.1); default true (every earlier plan).
    `clamp` (dry run only): max_users = clamp, start = clamp / 4, known levels above it dropped."""
    bad = set(spec) - SEARCH_KEYS
    if bad:
        raise ValueError(f"VALIDATE_SEARCH: unknown keys {sorted(bad)} (allowed: {sorted(SEARCH_KEYS)})")
    if "start" not in spec:
        raise ValueError("VALIDATE_SEARCH: `start` is required")
    start, top = int(spec["start"]), int(spec.get("max_users", spec["start"]))
    known = {int(u): {t: float(a) for t, a in att.items()} for u, att in (spec.get("known") or {}).items()}
    if clamp:  # the fake engine: a few tiny levels instead of thousands of users
        top, start = clamp, max(1, clamp // 4)
        known = {u: a for u, a in known.items() if u <= top}
    if not 1 <= start <= top:
        raise ValueError(f"VALIDATE_SEARCH: need 1 <= start <= max_users, got {start}, {top}")
    tiers = list(spec.get("tiers") or [])
    out = {
        "start": start,
        "max_users": top,
        "rel_tol": float(spec.get("rel_tol", 0.05)),
        "deadline_stop": True,
    }
    if tiers:
        out["tiers"] = tiers
    if known:
        out["known"] = {str(u): a for u, a in sorted(known.items())}
    if spec.get("confirm"):
        out["confirm"] = True
    if spec.get("below_start", True) is False:
        out["below_start"] = False
    return out


DRY_THINK_S = (
    0.2  # the dry run's think time (gpu_session_watch.write_dry_run_configs): a ~1 s window sees requests
)
DRY_OUT_TOK = (
    8  # the dry run's answer length (as the dry experiments): 300 fake tokens outlast the 1 s window
)


def dry_workload(spec_text: str) -> dict:
    """VALIDATE_WORKLOAD for the fake engine: the same classes and prompts, think time fixed at DRY_THINK_S
    and answers of DRY_OUT_TOK tokens (the real minutes of think time and long answers leave the 1 s dry
    window empty)."""
    spec = yaml.safe_load(spec_text)
    classes = {name: {**c, "out_tok": DRY_OUT_TOK} for name, c in spec["classes"].items()}
    return {**spec, "classes": classes, "think": {"fixed_s": DRY_THINK_S}}


REPEAT_KEYS = {"levels", "seeds"}


def repeat_settings(spec: dict, clamp: int | None = None) -> dict:
    """VALIDATE_REPEATS → the experiment's `search` keys (cli.run): fixed levels, each once per seed.

      {"levels": [260, 560], "seeds": [1, 2, 3]}   levels run ascending, one engine start, each U once per
      seed (another request stream of the same load): levels/rep<seed>_U=<n>.*, see measure/repeats.py.
    A deadline stop ends the run cleanly before a repeat that would not fit (ok-partial, what was measured is
    reported). `clamp` (dry run only): the levels are scaled down so the highest = clamp (distinct, >= 1)."""
    bad = set(spec) - REPEAT_KEYS
    if bad or not spec.get("levels") or not spec.get("seeds"):
        raise ValueError(
            f"VALIDATE_REPEATS: needs `levels` and `seeds`, only those keys (got {sorted(spec)})"
        )
    levels = sorted({int(u) for u in spec["levels"]})
    seeds = [int(x) for x in spec["seeds"]]
    if min(levels) < 1 or len(set(seeds)) != len(seeds):
        raise ValueError(f"VALIDATE_REPEATS: levels must be >= 1 and seeds distinct, got {levels}, {seeds}")
    if clamp:
        levels = sorted({max(1, round(clamp * u / levels[-1])) for u in levels})
    return {"fixed": True, "levels": levels, "repeat_seeds": seeds, "deadline_stop": True}


SIDECAR_KEYS = {
    "kind",
    "model",
    "mem_fraction",
    "rate_per_s",
    "input_tokens",
    "port",
    "engine_args",
    "limit_p95_ms",
    "max_tokens",  # vlm: streamed answer length (default 300)
    "image_px",  # vlm: side of the square synthetic image, multiple of 32 (default 1024 = 1024 image tokens)
}
SIDECAR_KINDS = ("embedding", "vlm")  # vlm = a rarely used vision LLM (plans one-l4-embed-vlm-sidecar*)
# SGLang --is-embedding: radix cache off (a repeated input would be a cache hit, not a measurement), short
# context (inputs <= 512 tokens; a small pool cannot hold 32k anyway)
SIDECAR_EMBED_FLAGS = {"is-embedding": True, "disable-radix-cache": True, "context-length": 2048}
# SGLang 0.5.20 serves Qwen3VLForConditionalGeneration with the checkpoint's own chat template (no
# --chat-template); multimodal turns on by itself. Radix cache off (every image is new anyway), context 8k
# (~1000 image + 200 text + 300 answer tokens), triton_attn = 0.5.20's own vision-attention pick off Hopper,
# set here so the record step checks the flag; at most 16 requests in flight keeps its small pool honest.
SIDECAR_VLM_FLAGS = {
    "disable-radix-cache": True,
    "context-length": 8192,
    "mm-attention-backend": "triton_attn",
    "max-running-requests": 16,
}
# SGLang 0.5.20 (kv_cache_configurator): a process keeps (1 − mem-fraction-static) × the memory free at ITS
# start for runtime, so with the sidecars started first the share of the GPU still free at the end is
# Π(1 − fraction) over all processes (25a: 0.88 × 0.25 = 0.22; its LLM pool 137k tokens fits this rule).
MIN_FREE_SHARE = 0.12  # ~2.7 GiB of an L4 left for every process's CUDA context, activations and graphs


def sidecar_settings(spec: dict | list, experiment: dict, llm_fraction: float | None) -> list[dict]:
    """VALIDATE_SIDECAR (one object or a list) → the experiment's `sidecars:` (cli.run), checked.

      {"kind": "embedding", "model": "qwen3-embedding-0.6b", "mem_fraction": 0.12, "rate_per_s": 2.0,
       "input_tokens": 512, "port": 30100, "engine_args": {...}, "limit_p95_ms": 100}
      {"kind": "vlm", "model": "qwen3-vl-4b-fp8", "mem_fraction": 0.40, "rate_per_s": 0.05,
       "input_tokens": 200, "max_tokens": 300, "image_px": 1024}
    kind defaults to "embedding"; port 0 / unset = a free port. Each sidecar is SGLang (sglang-default +
    SIDECAR_EMBED_FLAGS or SIDECAR_VLM_FLAGS + mem-fraction-static = mem_fraction + engine_args) on the LLM's
    GPU, started in list order. The dry run's fake engine (an inline preset) stands in for it, with a literal
    model_path.

    Memory (note 26): SGLang 0.5.20 leaves (1 − mem-fraction-static) × the memory free when IT starts free
    after its static allocation (weights + KV pool). cli.run starts the sidecars first; the LLM, started
    last, gets KV ≈ frac_llm × (free after the sidecars) − LLM weights. So its own mem-fraction-static is
    required (`llm_fraction`, from VALIDATE_ENGINE_ARGS) and Π(1 − fraction) must stay >= MIN_FREE_SHARE."""
    specs = spec if isinstance(spec, list) else [spec]
    if not specs:
        raise ValueError("VALIDATE_SIDECAR: empty list")
    from shared.config import CONFIG_DIR, read_yaml

    models = read_yaml(CONFIG_DIR / "models.yaml")
    fake = isinstance(
        experiment.get("engine"), dict
    )  # dry run / tests: the fake engine serves the sidecar too
    out, ports = [], set()
    for one in specs:
        bad = set(one) - SIDECAR_KEYS
        if bad:
            raise ValueError(
                f"VALIDATE_SIDECAR: unknown keys {sorted(bad)} (allowed: {sorted(SIDECAR_KEYS)})"
            )
        kind = one.get("kind", "embedding")
        if kind not in SIDECAR_KINDS:
            raise ValueError(f"VALIDATE_SIDECAR: kind {kind!r} not implemented (have {SIDECAR_KINDS})")
        if one.get("model") not in models:
            raise ValueError(f"VALIDATE_SIDECAR: unknown model {one.get('model')!r} (configs/models.yaml)")
        frac, rate = float(one.get("mem_fraction", 0)), float(one.get("rate_per_s", 0))
        n_tok = int(one.get("input_tokens", 0))
        if not (0 < frac <= 0.5 and rate > 0 and 1 <= n_tok <= 2048):
            raise ValueError(
                "VALIDATE_SIDECAR: need 0 < mem_fraction <= 0.5, rate_per_s > 0, 1 <= input_tokens <= 2048, "
                f"got {frac}, {rate}, {n_tok}"
            )
        port = int(one.get("port") or 0)
        if port and (not 1024 <= port <= 65535 or port in ports):
            raise ValueError(f"VALIDATE_SIDECAR: port {port} out of range or used twice")
        ports.add(port)
        vlm = {}
        if kind == "vlm":
            vlm = {"max_tokens": int(one.get("max_tokens", 300)), "image_px": int(one.get("image_px", 1024))}
            if not (
                1 <= vlm["max_tokens"] <= 2048 and 64 <= vlm["image_px"] <= 2048 and vlm["image_px"] % 32 == 0
            ):
                raise ValueError(
                    "VALIDATE_SIDECAR vlm: need 1 <= max_tokens <= 2048 and image_px a multiple of 32 in "
                    f"64..2048, got {vlm['max_tokens']}, {vlm['image_px']}"
                )
        elif "max_tokens" in one or "image_px" in one:
            raise ValueError("VALIDATE_SIDECAR: max_tokens / image_px are vlm keys")
        base = SIDECAR_VLM_FLAGS if kind == "vlm" else SIDECAR_EMBED_FLAGS
        flags = {**base, "mem-fraction-static": frac, **(one.get("engine_args") or {})}
        side = {
            "kind": kind,
            "model": one["model"],
            "engine": experiment["engine"] if fake else "sglang-default",
            "engine_args": {} if fake else flags,
            "port": 0 if fake else port,  # the dry run: any free port
            "rate_per_s": rate,
            "input_tokens": n_tok,
            "limit_p95_ms": float(one.get("limit_p95_ms", 100.0)),
            **vlm,
        }
        if fake:
            side["model_path"] = experiment.get("model_path", "-")
        out.append(side)
    if llm_fraction is None:
        raise ValueError(
            "VALIDATE_SIDECAR: set the LLM's mem-fraction-static in VALIDATE_ENGINE_ARGS (note 26)"
        )
    free = 1 - float(llm_fraction)
    for o in specs:
        free *= 1 - float(o["mem_fraction"])
    if free < MIN_FREE_SHARE - 1e-9:
        raise ValueError(
            f"VALIDATE_SIDECAR: the mem fractions leave {free:.3f} of the GPU free < {MIN_FREE_SHARE} "
            "(note 26)"
        )
    return out


def build_validation(
    experiment: dict,
    capacity: dict,
    tier: str = "standard",
    measure_s: float = VALIDATION_MEASURE_S,
    max_users: int | None = None,
    users: list[int] | None = None,
    engine_args: dict | None = None,
    lora: dict | None = None,
    lora_root: str = "~/loras",
    base: dict | None = None,
    engine: str | None = None,
    search: dict | None = None,
    repeats: dict | None = None,
    lora_kind: str | None = None,
    replicas: dict | None = None,
    workers: int | None = None,
    model: str | None = None,
    sidecar: dict | list | None = None,
    workload: str | None = None,
    warmup_s: float | None = None,
    telemetry: str | None = None,
) -> tuple[dict, list[int]]:
    """Runs at given user counts with the REAL think time, exactly those levels (`fixed`; a plain search would
    go on below a failing U), users starting in steady state (`stationary_start`), one engine start. Default:
    the predicted U (Little, mean Z) alone; `users` = several levels (session #4: Little's U = 498 failed the
    standard tier, so the real capacity is bracketed below it). `base` = the LoRA preflight's overrides (bf16
    fallback), `lora` = VALIDATE_LORA (adapters served + each user's adapter pick). `engine` = another engine
    preset (VALIDATE_ENGINE, e.g. vllm-default): it REPLACES the reused config's engine and flags (the old
    engine's, e.g. SGLang's attention-backend would stop vLLM); `engine_args` = the new engine's own.

    `search` = VALIDATE_SEARCH (find the MAX U instead of fixed levels; exclusive with `users`): {start,
    max_users, rel_tol, tiers, known, confirm} → CapacitySearch from `start` (ramp ×2 up to `max_users`, then
    bisect to rel_tol), with a deadline stop. See search_settings. Returns [start] as the levels.

    `repeats` = VALIDATE_REPEATS ({levels, seeds}; exclusive with `users` and `search`): the fixed
    levels, each measured once per seed, with a deadline stop. See repeat_settings.

    `lora_kind` ("sglang" | "vllm"): whose LoRA flags / request style `lora` needs; default = the kind of
    `engine`, else of the experiment's engine (the dry run passes the plan's kind: its engine is a fake).

    `replicas` = VALIDATE_REPLICAS (plans two-l4-*, G3): {"n": 2, "policy": "round_robin" | "least_loaded" |
    "length_aware" | "prefix_hash", "long_threshold_tokens": 3000, ...} → experiment `replicas:` (n copies of
    the engine, one per GPU, behind the replica router; cli.run). Checked here (gateway.policies.replica_spec)
    so a bad plan fails on the laptop. Combines with every level option above.

    `workers` = VALIDATE_WORKERS (K >= 1): the load generator runs the U users in K processes (search key
    `workers`, cli.run; note 16 §9.4); 1 / None = one process (nothing written: the config of every earlier
    run). Combines with everything above.

    `model` = VALIDATE_MODEL (a configs/models.yaml key, e.g. qwen3-30b-a3b-fp8): the reused experiment's
    weights are swapped for it (note 23, MoE); the engine flags stay (merge `engine_args` for tp / ep).

    `sidecar` = VALIDATE_SIDECAR (one object or a list; note 26): other models on the same GPU, each with its
    own load during every level → experiment `sidecars:` (see sidecar_settings). Unset = nothing changes.

    `workload` = VALIDATE_WORKLOAD (a workload spec path, e.g. configs/workloads/vlm-images.yaml, note 28):
    replaces the reused experiment's `workload:` (class `vlm` = image requests). Unset = unchanged.

    `warmup_s` = VALIDATE_WARMUP_S: seconds of load before each level's measured window (search key
    `warmup_s`; the reused capacity config has 30 s). A cache that needs minutes to fill (KV offload, note 20
    §3e: 5 min shows half of the 20-60 min effect) sets 1200. Unset = the reused config's, nothing changes.

    `telemetry` = VALIDATE_TELEMETRY ("1" = the defaults, "0" = off, or a JSON object {interval_s, noise_gate,
    idle_util_max_pct, idle_s}; plan gpu-optimization 0.5 / 0.9 / 0.10): experiment key `telemetry` (cli.run:
    per-second nvidia-smi clocks / throttle reasons, engine and client CPU / RSS, noise gate). Checked here
    (measure.telemetry.telemetry_settings) so a bad value fails on the laptop. Unset = no change."""
    if search and users:
        raise ValueError("VALIDATE_USERS and VALIDATE_SEARCH cannot be combined")
    if repeats and (search or users):
        raise ValueError("VALIDATE_REPEATS cannot be combined with VALIDATE_USERS or VALIDATE_SEARCH")
    experiment = apply_base(experiment, base)
    if model:
        from shared.config import CONFIG_DIR, read_yaml

        if model not in read_yaml(CONFIG_DIR / "models.yaml"):
            raise ValueError(f"VALIDATE_MODEL: unknown model {model!r} (configs/models.yaml)")
        if "model_path" not in experiment:  # a literal model_path (dry run, tests) stays, as in apply_base
            experiment = {**experiment, "model": model}
    if workload:
        from workload.spec.spec import WorkloadSpec

        path = (
            Path(workload) if Path(workload).is_absolute() else Path(__file__).resolve().parents[2] / workload
        )
        if not path.is_file():
            raise ValueError(f"VALIDATE_WORKLOAD: no workload spec at {workload!r}")
        WorkloadSpec.from_yaml(path.read_text())  # a bad spec fails here, on the laptop
        experiment = {**experiment, "workload": workload}
    row = next(t for t in capacity["tiers"] if t["tier"] == tier)
    levels = sorted(set(users or [int(round(row["users_mean_z"]))]))
    if max_users:  # dry-run guard: the fake engine's R is tiny, so Little's U would be huge
        levels = sorted({min(u, max_users) for u in levels})
    if repeats:
        sc = {**experiment.get("search", {}), **repeat_settings(repeats, max_users)}
        levels = sc["levels"]
        sc.update(start=levels[0], max_users=levels[-1], rel_tol=0)
    elif search:
        cfg = search_settings(search, max_users)
        levels = [cfg["start"]]
        sc = {**experiment.get("search", {}), **cfg}
        sc.pop("fixed", None)
        sc.pop("levels", None)
    else:
        sc = {**experiment.get("search", {}), "start": levels[0], "max_users": levels[-1], "rel_tol": 0}
        sc.update(fixed=True, levels=levels)
    sc.update(stationary_start=True, measure_s=measure_s, max_measure_s=measure_s + 300)
    sc.pop("min_requests", None)
    if warmup_s is not None:
        if float(warmup_s) < 0:
            raise ValueError(f"VALIDATE_WARMUP_S: must be >= 0, got {warmup_s}")
        sc["warmup_s"] = float(warmup_s)
    if workers is not None and int(workers) < 1:
        raise ValueError(f"VALIDATE_WORKERS: must be >= 1, got {workers}")
    if workers and int(workers) > 1:
        sc["workers"] = int(workers)
    exp = {**experiment, "name": f"{experiment['name']}-validate", "search": sc}
    if telemetry is not None and str(telemetry).strip() not in ("", "0"):
        from measure.telemetry import telemetry_settings

        raw = str(telemetry).strip()
        value = True if raw == "1" else json.loads(raw)
        try:
            exp["telemetry"] = telemetry_settings(value)
        except ValueError as e:
            raise ValueError(f"VALIDATE_TELEMETRY: {e}") from e
    if engine:
        exp["engine"] = engine
        exp["engine_args"] = dict(engine_args or {})
    elif (
        engine_args
    ):  # e.g. #4e: the winner + chunked-prefill-size 256 (prefill stalls broke short answers' TPOT)
        exp["engine_args"] = {**(experiment.get("engine_args") or {}), **engine_args}
    if lora:
        kind = lora_kind or lora_engine_kind(experiment, engine)
        exp["lora"], flags = lora_settings(lora, lora_root, kind)
        exp["engine_args"] = {**(exp.get("engine_args") or {}), **flags}
    if replicas:
        exp["replicas"] = replica_settings(replicas)
    if sidecar:
        llm_fraction = (exp.get("engine_args") or {}).get("mem-fraction-static")
        exp["sidecars"] = sidecar_settings(sidecar, exp, llm_fraction)
    return exp, levels


def replica_settings(spec: dict) -> dict:
    """VALIDATE_REPLICAS → the experiment's `replicas:` (checked, defaults filled): gateway/policies.py."""
    from gateway.policies import replica_spec

    try:
        return replica_spec(spec)
    except ValueError as e:
        raise ValueError(f"VALIDATE_REPLICAS: {e}") from e


def quality_verdict(kl: dict, noise: dict) -> dict:
    from quality.compare import Comparison, within_noise

    fields = ("compared", "matched", "top1_agree", "mean_kl")
    cand = Comparison(**{k: kl[k] for k in fields})
    floor = Comparison(**{k: noise[k] for k in fields})
    return {"kl": kl, "noise": noise, "within_noise": within_noise(cand, floor)}


def _engine_f7(exp_dir: Path, name: str, model: dict, args: dict, env: dict, engine="sglang-default"):
    from cli.run import _model
    from measure.engine import Engine
    from shared.config import CONFIG_DIR, read_yaml

    path, _ = _model(model)
    preset = engine if isinstance(engine, dict) else read_yaml(CONFIG_DIR / "engines" / f"{engine}.yaml")
    return Engine(
        preset,
        python=os.environ.get("ENGINE_PYTHON", sys.executable),
        model_path=path,
        port=0,
        log_path=exp_dir / f"f7-{name}.server.log",
        overrides=args,
        env=env,
    )


def _kl(ref_url: str, cand_url: str, out: Path, prompts: list[str]) -> dict:
    import asyncio

    import httpx

    from cli.quality import run_kl

    async def go():
        async with httpx.AsyncClient(base_url=ref_url) as ref, httpx.AsyncClient(base_url=cand_url) as cand:
            return await run_kl(ref, cand, "default", prompts, n_tokens=32, top_k=5)

    result = {"check": "kl", **asyncio.run(go()).__dict__}
    out.write_text(json.dumps(result, indent=2))
    return result


def load_prompts(n: int, prompts_file: Path | None) -> list[str]:
    """Real corpus text (the session) or one prompt per line from a fixture file (dry run / offline)."""
    if prompts_file:
        lines = [x for x in prompts_file.read_text().splitlines() if x.strip()]
        return [lines[i % len(lines)] for i in range(n)]
    from cli.quality import _kl_prompts

    return _kl_prompts(n, 0)


def f7_placement(f7: dict, gpus: str, side: str = "candidate") -> tuple[dict, dict, dict, dict]:
    """(ref args, `side` args, ref env, `side` env); side = "candidate" (FP8) or "noise" (bf16 variant).

    With two GPUs (F7_GPUS="0,1") the second engine gets its own GPU and the engine's default memory fraction;
    otherwise both share one GPU at mem-fraction 0.42 each. SGLang 0.5.20 sizes the KV pool from the memory
    free at start, so a second engine on a shared L4 OOMs (run #3b, twice)."""
    ids = [g.strip() for g in gpus.split(",") if g.strip()]
    other = f7.get(side, f7["reference"])  # older f7.json without "noise": falls back to the reference flags
    if len(ids) < 2:
        return f7["reference"], other, f7["env"], f7["env"]
    own = lambda args: {k: v for k, v in args.items() if k != "mem-fraction-static"}  # noqa: E731
    return (
        own(f7["reference"]),
        own(other),
        {**f7["env"], "CUDA_VISIBLE_DEVICES": ids[0]},
        {**f7["env"], "CUDA_VISIBLE_DEVICES": ids[1]},
    )


def run_quality_f7(
    f7: dict,
    out_dir: Path,
    n_prompts: int = 200,
    ready_timeout_s: float = 900,
    prompts_file: Path | None = None,
) -> dict:
    engine = f7.get("engine", "sglang-default")
    ref_args, cand_args, ref_env, cand_env = f7_placement(f7, os.environ.get("F7_GPUS", ""))
    _, noise_args, _, noise_env = f7_placement(f7, os.environ.get("F7_GPUS", ""), side="noise")
    ref = _engine_f7(out_dir, "bf16", f7["model_ref"], ref_args, ref_env, engine)
    prompts = load_prompts(n_prompts, prompts_file)
    with ref:
        ref.wait_ready(ready_timeout_s)
        # one second engine at a time (fits next to the reference): FP8 first, then the bf16 noise variant
        with _engine_f7(out_dir, "fp8", f7["model_cand"], cand_args, cand_env, engine) as cand:
            cand.wait_ready(ready_timeout_s)
            kl = _kl(ref.base_url, cand.base_url, out_dir / "kl.json", prompts)
        with _engine_f7(out_dir, "bf16-noise", f7["model_ref"], noise_args, noise_env, engine) as alt:
            alt.wait_ready(ready_timeout_s)
            noise = _kl(ref.base_url, alt.base_url, out_dir / "kl-noise.json", prompts)
    result = quality_verdict(kl, noise)
    (out_dir / "quality.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def run_quality_soft(f7: dict, out_dir: Path, **kw) -> dict:
    """F7 must never take the session down: on any failure (OOM, engine crash) record it and report FP8 off.

    Both engines are context managers inside run_quality_f7, so they are killed on the way out.
    """
    try:
        result = {"ok": True, **run_quality_f7(f7, out_dir, **kw)}
    except Exception as e:
        print(f"WARNING: quality step failed, FP8 stays off: {e!r}", file=sys.stderr)
        result = {"ok": False, "error": repr(e), "within_noise": False}
        (out_dir / "quality.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def fp8_ok(path: Path) -> bool:
    return bool(path.exists() and json.loads(path.read_text()).get("within_noise", False))


# =====================================================================================================
# plan quant-cache (was GPU session 4, scripts/session4_steps.py)
# =====================================================================================================
PRIVATE = (
    "_env",
    "_model",
    "_sampling",
    "_concurrency",
    "_engine",
)  # per-variant keys that are not engine flags
KV_FLAG = "kv-cache-dtype"
HICACHE_FLAGS = {"enable-hierarchical-cache": True, "hicache-size": 8}
# minutes per step / unit on 1×L4 (docs/ops/history/runbook-gpu-session-4.md); MARGIN = report + push + copy
QUANT_STEP_MIN = {
    "quality-label": 8,
    "probe-variant": 10,
    "capacity": 45,
    "validate": 18,
    "lora-preflight": 10,  # up to 3 engine starts (FP8, then the bf16 fallbacks) + 5 short requests each
    "cache-run": 17,
    "best-case": 15,  # >= one engine entry (start ~9 min + levels); the CLI skips what no longer fits
    "pd-debug": 6,  # >= one variant (~4 min: engine pair start + probes); the step skips what no longer fits
    "side-channel": 20,  # >= one engine entry (start ~6 min + one level); the CLI skips what no longer fits
}
QUANT_MARGIN_MIN = 10
SESSION3_STANDARD_USERS = 214  # session 3: flashinfer-mixed bf16, standard tier (note 06 §3) — fallback U
CACHE_MEASURE_S = 600
CACHE_RUNS = ("on", "off", "hicache")


# ---- pure builders ------------------------------------------------------------------------------------


def engine_args(base: dict, entry: dict | None) -> tuple[dict, dict, str | None]:
    """(flags, env, model) of one engine entry merged over the base flags; private keys popped.
    An entry with its own `_engine` (another preset, e.g. vllm-default) takes no base flags: they are the
    session engine's (SGLang's) and another engine would reject them."""
    entry = dict(entry or {})
    env = {k: str(v) for k, v in (entry.pop("_env", None) or {}).items()}
    model = entry.pop("_model", None)
    own_engine = entry.get("_engine") is not None
    for k in PRIVATE:
        entry.pop(k, None)
    return ({} if own_engine else {**base}) | entry, env, model


def weights_key(entry: dict | None) -> tuple[str | None, str | None]:
    """What changes the numbers: (weights, KV dtype). Kernels, chunking and scheduling do not (by design)."""
    entry = entry or {}
    return entry.get("_model"), entry.get(KV_FLAG)


def label_for(variant: dict | None, labels: dict, noise: str | None = None) -> str | None:
    """The quality label whose weights + KV dtype match the variant's (the noise label never matches)."""
    key = weights_key(variant)
    return next((name for name, e in labels.items() if name != noise and weights_key(e) == key), None)


def is_check_variant(variant: dict | None) -> bool:
    """A variant with its own sampling or levels (e.g. bf16-t07) is a side check, never a winner."""
    return bool(variant) and ("_sampling" in variant or "_concurrency" in variant)


def failed_keys(preflight: dict, engines: dict) -> set[tuple[str | None, str | None]]:
    """(weights, KV dtype) the preflight could not serve. An engine without a KV flag (int4) rules out its
    weights with any KV dtype; one with a KV flag (fp8-kvfp4) only that pair. Flag-only engines (hicache)
    never."""
    recs = preflight.get("engines") or {}
    out = set()
    for name, entry in engines.items():
        ok = (recs.get(name) or {}).get("ok", preflight.get(f"{name}_ok"))
        key = weights_key(entry)
        if ok is False and key != (None, None):
            out.add(key)
    return out


def drop_failed(entries: dict, bad: set[tuple[str | None, str | None]]) -> tuple[dict, list[str]]:
    """(kept entries, dropped names): entries on weights / KV dtype that failed the preflight are dropped."""

    def failed(entry: dict | None) -> bool:
        model, kv = weights_key(entry)
        return any(model == bm and (bkv is None or kv == bkv) for bm, bkv in bad)

    kept = {k: v for k, v in entries.items() if not failed(v)}
    return kept, [k for k in entries if k not in kept]


def allowed_variants(
    variants: dict, labels: dict, reference: str, noise: str | None, gate: dict | None
) -> list[str]:
    """Variants that may win: no side check, a quality label, and that label is the reference or passed."""
    out = []
    for name, v in variants.items():
        label = label_for(v, labels, noise)
        if is_check_variant(v) or label is None:
            continue
        if label == reference or (gate or {}).get(label, {}).get("pass"):
            out.append(name)
    return out


def best_config(winner: str, probe_exp: dict, template: dict) -> tuple[dict, dict]:
    """(capacity experiment, env) for the winner: template + base flags + the winner's flags and weights."""
    variants = probe_exp["variants"]
    if winner not in variants:
        raise KeyError(f"winner {winner!r} is not a variant of the probe experiment")
    flags, env, model = engine_args(probe_exp.get("engine_args", {}), variants[winner])
    exp = {**template, "engine_args": flags, "winner": winner}
    if model and "model_path" not in template:  # a literal model_path (dry run) serves every variant
        exp["model"] = model
    return exp, env


def standard_users(capacity: dict | None, tier: str = "standard") -> int | None:
    if not capacity:
        return None
    row = next((t for t in capacity.get("tiers", []) if t["tier"] == tier), None)
    return int(round(row["users_mean_z"])) if row and row.get("c_max") else None


def cache_configs(
    best: dict,
    templates: dict[str, dict],
    users: int,
    hicache_ok: bool,
    measure_s: float = CACHE_MEASURE_S,
) -> dict[str, dict]:
    """Fixed-level steady-state runs at U with the winner's engine: radix on, off, HiCache (if it started).

    Template engine_args go over the winner's; weights, sampling and canary come from the winner's config."""
    out = {}
    for run in CACHE_RUNS:
        if run == "hicache" and not hicache_ok:
            continue
        t = templates["off" if run == "off" else "on"]
        flags = {**best.get("engine_args", {}), **t.get("engine_args", {})}
        if run == "hicache":
            flags |= HICACHE_FLAGS
        exp = {**t, "name": f"g4-cache-{run}", "engine_args": flags}
        for key in ("model", "model_path", "engine", "sampling", "canary", "slo_tiers", "pass_ratio"):
            if key in best:
                exp[key] = best[key]
        if "model_path" in exp:
            exp.pop("model", None)
        cap = {"tiers": [{"tier": "standard", "users_mean_z": users}]}
        exp, _ = build_validation(exp, cap, measure_s=measure_s)
        exp["name"] = f"g4-cache-{run}"
        out[f"cache-{run}"] = exp
    return out


def deadline_for(session_deadline: float | None, reserve_min: float) -> float | None:
    return None if session_deadline is None else session_deadline - 60 * reserve_min


# ---- engines (preflight, quality) ---------------------------------------------------------------------


def label_preset(session_exp: dict, entry: dict | None) -> dict:
    """Engine preset of a quality label / variant entry: its own `_engine` (a configs/engines name
    or an inline preset dict) or the session's `engine`."""
    from shared.config import CONFIG_DIR, read_yaml

    eng = (entry or {}).get("_engine") or session_exp["engine"]
    return eng if isinstance(eng, dict) else read_yaml(CONFIG_DIR / "engines" / f"{eng}.yaml")


def quality_api(preset: dict) -> str:
    """How the quality pack reaches an engine: `api` of the preset, else vllm for kind vllm, else sglang."""
    return preset.get("api") or ("vllm" if preset.get("kind") == "vllm" else "sglang")


def _engine_pack(session_exp: dict, entry: dict | None, log_path: Path):
    from cli.run import _model
    from measure.engine import Engine

    flags, env, model = engine_args(session_exp.get("engine_args", {}), entry)
    if model and "model_path" not in session_exp:
        path, _ = _model({"model": model})
    else:
        path, _ = _model(session_exp)
    return Engine(
        label_preset(session_exp, entry),
        python=os.environ.get("ENGINE_PYTHON", sys.executable),
        model_path=path,
        port=0,
        log_path=log_path,
        overrides=flags,
        env=env,
    )


def check_chat(url: str, extra: dict | None = None) -> str:
    """One short chat answer (non-empty) or an error; `extra` joins the body (e.g. lora_check_body("a0"))."""
    import httpx

    body = {
        "model": "default",
        "messages": [{"role": "user", "content": "Say hello in three words."}],
        "max_tokens": 16,
        "temperature": 0,
        **(extra or {}),
    }
    r = httpx.post(f"{url}/v1/chat/completions", json=body, timeout=120)
    r.raise_for_status()
    text = r.json()["choices"][0]["message"]["content"]
    if not text or not text.strip():
        raise ValueError("empty chat answer")
    return text


def check_generate(url: str) -> int:
    """SGLang /generate with prompt logprobs (the quality pack's lm tasks): returns the positions seen."""
    import httpx

    body = {
        "text": "The quick brown fox jumps over the lazy dog.",
        "sampling_params": {"max_new_tokens": 1, "temperature": 0},
        "return_logprob": True,
        "logprob_start_len": 0,
        "top_logprobs_num": 1,
    }
    r = httpx.post(f"{url}/generate", json=body, timeout=120)
    r.raise_for_status()
    meta = r.json()["meta_info"]
    tokens, tops = meta["input_token_logprobs"], meta["input_top_logprobs"]
    if not tokens or len(tokens) != len(tops):
        raise ValueError(f"bad prompt logprobs: {len(tokens or [])} tokens, {len(tops or [])} top lists")
    return len(tokens)


def missing_flags(help_text: str, flags: list[str]) -> list[str]:
    return [f for f in flags if f"--{f}" not in help_text]


def run_preflight(session_exp: dict, out_dir: Path, help_text: str | None = None) -> dict:
    """Smoke-start each preflight engine (health + one chat + /generate logprobs); never raises."""
    cfg = session_exp.get("preflight", {})
    result: dict = {"errors": [], "engines": {}, "missing_flags": []}
    if help_text is not None:
        result["missing_flags"] = missing_flags(help_text, cfg.get("flags", []))
        result["errors"] += [f"flag --{f} missing in this sglang" for f in result["missing_flags"]]
    gen: list[bool] = []
    for name, entry in (cfg.get("engines") or {}).items():
        rec: dict = {"ok": False}
        flags = engine_args({}, entry)[0]
        missing = [f for f in flags if f in result["missing_flags"]]
        if missing:
            rec["error"] = f"flags missing: {missing}"
        else:
            t0 = time.time()
            try:
                with _engine_pack(session_exp, entry, out_dir / "preflight" / f"{name}.server.log") as eng:
                    eng.wait_ready(cfg.get("ready_timeout_s", 900))
                    rec["ready_s"] = round(time.time() - t0, 1)
                    rec["chat"] = check_chat(eng.base_url)[:200]
                    rec["ok"] = True
                    try:
                        rec["generate_positions"] = check_generate(eng.base_url)
                        gen.append(True)
                    except Exception as e:
                        rec["generate_error"] = f"{type(e).__name__}: {e}"[-300:]
                        result["errors"].append(f"{name} /generate: {rec['generate_error']}")
                        gen.append(False)
            except Exception as e:
                rec["error"] = f"{type(e).__name__}: {e}"[-600:]
        if not rec["ok"]:
            result["errors"].append(f"{name}: {rec['error']}")
        result["engines"][name] = rec
    engines = result["engines"]
    result["int4_ok"] = engines.get("int4", {}).get("ok", False)
    result["hicache_ok"] = engines.get("hicache", {}).get("ok", False)
    result["generate_ok"] = bool(gen) and all(gen)
    (out_dir / "preflight.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def run_lora_preflight(
    experiment: dict,
    bases: dict[str, dict],
    spec: dict,
    root: str,
    out_dir: Path,
    ready_timeout_s: float = 600,
    kind: str = "sglang",
) -> dict:
    """Start the validation engine with LoRA on each base in order (FP8 first) until one answers a request per
    checked adapter and one base request; write out_dir/lora-base.json (lora_verdict). Never raises.
    vLLM (`kind`): the adapter is the request's `model`; the record also says whether an adapter's answer
    differs from the base's (`adapter_differs`: false = adapters look ignored: a warning, not a failure)."""
    _, flags = lora_settings(spec, root, kind)
    n_check = min(int(spec["n"]), LORA_PREFLIGHT_CHECKS)
    tried: dict[str, dict] = {}
    for name, overrides in bases.items():
        exp = apply_base(experiment, overrides)
        exp = {**exp, "engine_args": {**(exp.get("engine_args") or {}), **flags}}
        rec: dict = {"ok": False, "model": exp.get("model", exp.get("model_path"))}
        t0 = time.time()
        try:
            with _engine_pack(exp, None, out_dir / "lora-preflight" / f"{name}.server.log") as eng:
                eng.wait_ready(ready_timeout_s)
                rec["ready_s"] = round(time.time() - t0, 1)
                answers = {"base": check_chat(eng.base_url)[:80]}
                for i in range(n_check):
                    answers[f"a{i}"] = check_chat(eng.base_url, lora_check_body(f"a{i}", kind))[:80]
                rec["answers"], rec["ok"] = answers, True
                if kind == "vllm":
                    rec["adapter_differs"] = any(
                        v != answers["base"] for k, v in answers.items() if k != "base"
                    )
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"[-600:]
        tried[name] = rec
        print(f"[lora-preflight] {name}: {'OK' if rec['ok'] else 'FAILED ' + rec['error']}", flush=True)
        if rec.get("adapter_differs") is False:
            print(
                f"[lora-preflight] WARNING {name}: every adapter answered like the base (LoRA ignored?)",
                flush=True,
            )
        if rec["ok"]:
            break
    verdict = {**lora_verdict(tried, bases), "lora": spec}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "lora-base.json").write_text(json.dumps(verdict, indent=2) + "\n")
    return verdict


def run_quality_pack(
    session_exp: dict,
    preflight: dict | None,
    out_dir: Path,
    corpus_dir: Path | None = None,
    deadline: float | None = None,
    only: list[str] | None = None,
) -> dict:
    """One engine at a time: start → quality pack → stop. Existing raw files are kept (resume).
    `only`: measure just these labels (the others are expected as reused raw files)."""
    from cli.quality import pack
    from workload.corpus.build import DATA_DIR

    cfg = session_exp["quality"]
    raw = out_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    status_path = out_dir / "labels.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    engines = (session_exp.get("preflight") or {}).get("engines") or {}
    labels, dropped = drop_failed(cfg["labels"], failed_keys(preflight or {}, engines))
    if only is not None:
        unknown = sorted(set(only) - set(cfg["labels"]))
        if unknown:
            raise SystemExit(f"--only: unknown quality labels {unknown} (known: {sorted(cfg['labels'])})")
        labels = {k: v for k, v in labels.items() if k in only}
    for name in dropped:
        status[name] = {"status": "skipped", "why": "its weights / KV dtype failed the preflight"}
    for label, entry in labels.items():
        out = raw / f"{label}.jsonl"
        if out.exists():
            status.setdefault(label, {"status": "ok", "why": "raw file already there"})
            continue
        why = skip_reason(time.time(), deadline, QUANT_STEP_MIN["quality-label"], 0)
        if why:
            status[label] = {"status": "skipped", "why": why}
            print(f"[quality] {label} {why}", flush=True)
            continue
        t0 = time.time()
        try:
            with _engine_pack(session_exp, entry, out_dir / f"{label}.server.log") as eng:
                eng.wait_ready(cfg.get("ready_timeout_s", 900))
                r = pack(
                    eng.base_url,
                    label,
                    out,
                    cfg.get("n", 50),
                    cfg.get("seed", 0),
                    cfg.get("concurrency", 16),
                    "default",
                    corpus_dir or DATA_DIR / "corpus",
                    quality_api(label_preset(session_exp, entry)),
                )
            if not r["n_tasks"]:  # an empty / missing held-out corpus would "pass" every threshold
                raise RuntimeError(f"no quality tasks built (corpus {corpus_dir or DATA_DIR / 'corpus'})")
            status[label] = {"status": "ok", "errors": r["errors"], "s": round(time.time() - t0)}
        except Exception as e:
            out.unlink(missing_ok=True)
            status[label] = {"status": "error", "why": f"{type(e).__name__}: {e}"[-600:]}
            print(f"[quality] {label} FAILED, continuing: {status[label]['why'][-200:]}", flush=True)
        status_path.write_text(json.dumps(status, indent=2) + "\n")
    status_path.write_text(json.dumps(status, indent=2) + "\n")
    return status


# ---- reuse of earlier sessions (plan param REUSE_FROM) -------------------------------------------------
MAX_REUSE_ERROR_SHARE = 0.05  # = quality.score.MAX_ERROR_SHARE: above it a label is not a measurement
PROBE_SAME_KEYS = ("model", "engine", "engine_args", "workload", "prompts", "sampling", "probe", "seed")


def quality_reusable(
    label: str, cfg: dict, base_args: dict, meta: dict, rows: list[dict], old_session: dict | None
) -> tuple[bool, str]:
    """May an earlier raw file stand in for this label? Same n / seed, ≤ 5 % failed tasks, and (when the
    earlier session saved its config) the same engine flags + weights for the label."""
    if meta.get("n") != cfg.get("n", 50) or meta.get("seed") != cfg.get("seed", 0):
        return False, f"other n / seed ({meta.get('n')}/{meta.get('seed')})"
    if not rows:
        return False, "no rows"
    share = sum("error" in r for r in rows) / len(rows)
    if share > MAX_REUSE_ERROR_SHARE:
        return False, f"{share:.0%} failed tasks"
    if old_session is None:
        return True, "same label, n, seed; earlier config not saved (flags unverified)"
    old_q = old_session.get("quality") or {}
    old_entry = (old_q.get("labels") or {}).get(label)
    if old_entry is None:
        return False, "label absent from the earlier config"
    if engine_args(old_session.get("engine_args") or {}, old_entry) != engine_args(
        base_args, cfg["labels"][label]
    ):
        return False, "other engine flags / weights"
    return True, "same label, flags, weights, n, seed"


def probe_reusable(exp: dict, old_exp: dict, variant: str) -> bool:
    """Same variant definition and the same experiment around it (engine, workload, sampling, levels)."""
    if variant not in (old_exp.get("variants") or {}):
        return False
    same = all((exp.get(k) or None) == (old_exp.get(k) or None) for k in PROBE_SAME_KEYS)
    return same and (exp["variants"][variant] or {}) == (old_exp["variants"][variant] or {})


def reuse_quality(
    session_exp: dict, sources: list[Path], out_dir: Path, skip: tuple[str, ...] | list[str] = ()
) -> dict:
    """Copy earlier raw files into out_dir/raw (run_quality_pack then skips those labels). {label: record}.
    `skip`: labels to measure afresh whatever the sources hold."""
    import shutil

    from quality.pack import read_raw

    cfg, done = session_exp["quality"], {}
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)
    for label in cfg["labels"]:
        if label in skip or (out_dir / "raw" / f"{label}.jsonl").exists():
            continue
        for src in sources:
            raw = src / "quality" / "raw" / f"{label}.jsonl"
            if not raw.exists():
                continue
            meta, rows = read_raw(raw)
            ok, why = quality_reusable(
                label,
                cfg,
                session_exp.get("engine_args") or {},
                meta,
                rows,
                _read(src / "configs" / "session.yaml"),
            )
            if ok:
                shutil.copy2(raw, out_dir / "raw" / f"{label}.jsonl")
                done[label] = {"from": str(src), "why": why}
                break
            done.setdefault(label, {"from": None, "why": f"{src.name}: {why}"})
    return done


def measured_kind(session_exp: dict, labels: list[str]) -> str:
    """Engine kind (sglang | vllm | custom) of the given quality labels; two kinds cannot share the one venv
    a step stages, so that is an error."""
    known = (session_exp.get("quality") or {}).get("labels") or {}
    missing = [k for k in labels if k not in known]
    if missing or not labels:
        raise SystemExit(f"quality labels {missing or labels} not in the experiment (known: {sorted(known)})")
    kinds = {label_preset(session_exp, known[k]).get("kind") for k in labels}
    if len(kinds) != 1:
        raise SystemExit(
            f"labels {labels} run on different engine kinds {sorted(map(str, kinds))}: one step each"
        )
    return kinds.pop()


def check_quality_inputs(session_exp: dict, raw_dir: Path, measure: list[str]) -> list[str]:
    """Problems that would make a quality comparison meaningless, before any engine starts: every label NOT
    measured here must be a reused raw file with this experiment's n / seed, the same task count as the
    others and <= 5 % failed tasks; the reference and noise labels must exist. [] = fine."""
    from quality.pack import read_raw

    cfg = session_exp["quality"]
    labels = list(cfg["labels"])
    problems = [f"{role} label {cfg[role]!r} is not in the experiment" for role in ("reference", "noise")
                if cfg.get(role) and cfg[role] not in labels]  # fmt: skip
    n_tasks = {}
    for label in labels:
        if label in measure:
            continue
        path = raw_dir / f"{label}.jsonl"
        if not path.exists():
            problems.append(f"{label}: no reused raw file (REUSE_FROM must hold a complete {label}.jsonl)")
            continue
        meta, rows = read_raw(path)
        if (meta.get("n"), meta.get("seed")) != (cfg.get("n", 50), cfg.get("seed", 0)):
            want = f"{cfg.get('n', 50)}/{cfg.get('seed', 0)}"
            problems.append(f"{label}: n / seed {meta.get('n')}/{meta.get('seed')} != {want}")
        share = sum("error" in r for r in rows) / len(rows) if rows else 1.0
        if share > MAX_REUSE_ERROR_SHARE:
            problems.append(f"{label}: {share:.0%} failed tasks")
        n_tasks[label] = meta.get("n_tasks")
    if len(set(n_tasks.values())) > 1:
        problems.append(f"reused files hold different task counts: {n_tasks}")
    return problems


def reuse_probe(exp: dict, sources: list[Path], run_dir: Path) -> dict:
    """Seed run_dir/probe.parquet with earlier ok rows of identical variants (cli.probe skips done levels)."""
    import polars as pl

    run_dir.mkdir(parents=True, exist_ok=True)
    out = run_dir / "probe.parquet"
    have = pl.read_parquet(out) if out.exists() else None
    taken: dict = {}
    for src in sources:
        old_exp, old_pq = _read(src / "probe" / "config.resolved.yaml"), src / "probe" / "probe.parquet"
        if not old_exp or not old_pq.exists():
            continue
        old = pl.read_parquet(old_pq)
        for variant in exp.get("variants") or {}:
            if variant in taken or not probe_reusable(exp, old_exp, variant):
                continue
            rows = old.filter((pl.col("variant") == variant) & (pl.col("status") == "ok"))
            if have is not None:
                rows = rows.join(
                    have.select("variant", "concurrency"), on=["variant", "concurrency"], how="anti"
                )
            if rows.height:
                have = rows if have is None else pl.concat([have, rows], how="diagonal_relaxed")
                taken[variant] = {"from": str(src), "levels": sorted(rows["concurrency"].to_list())}
    if taken:
        have.write_parquet(out)
    return taken


def _record_reuse(out: Path, kind: str, records: dict) -> None:
    path = out / "reuse.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    data[kind] = {**data.get(kind, {}), **records}
    path.write_text(json.dumps(data, indent=2) + "\n")


# ---- dry run ------------------------------------------------------------------------------------------


def write_dry_configs(out: Path) -> dict[str, str]:
    """Session-4 experiments on the fake engine (tiny windows); returns the driver's env overrides."""
    import importlib.util

    root = Path(__file__).resolve().parents[2]
    out.mkdir(parents=True, exist_ok=True)
    spec_mod = importlib.util.spec_from_file_location(
        "fake_corpus", root / "tests" / "fakes" / "fake_corpus.py"
    )
    fake_corpus = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(fake_corpus)
    fake_corpus.write_corpus(out / "corpus", n_per_class=60)
    spec = out / "spec.yaml"
    spec.write_text(  # two turns (the prefix cache has something to reuse), short think time
        "name: s\nclasses:\n  chat: {share: 1.0, first_tok: 20, followup_tok: 5, out_tok: 8}\n"
        "turns: 2\nthink: {fixed_s: 0.2}\n"
    )
    fake = str(root / "tests" / "fakes" / "fake_engine.py")
    engine = {
        "kind": "custom",
        "health": "/health",
        "command": [sys.executable, fake, "--port", "{port}", "--slowdown-at", "4"],
    }
    common = {
        "model_path": "-",
        "engine": engine,
        "workload": str(spec),
        "prompts": "words",
        "slo_tiers": {"standard": {"ttft_s": 1.0, "tpot_s": 0.050}},
        "pass_ratio": 0.9,
        "results_dir": str(out / "results"),
        "sampling": {"temperature": 0},
        "seed": 0,
    }
    int4 = {"_model": "qwen3-4b-w4a16"}
    kv = {KV_FLAG: "fp8_e4m3"}
    session = {
        **common,
        "name": "dry-session",
        "engine_args": {},
        "preflight": {
            "ready_timeout_s": 5,
            "flags": [],
            "engines": {"int4": int4, "hicache": dict(HICACHE_FLAGS)},
        },
        "quality": {
            "n": 3,
            "concurrency": 4,
            "ready_timeout_s": 5,
            "reference": "bf16",
            "noise": "bf16-noise",
            "labels": {
                "bf16": {},
                "fp8": {"_model": "qwen3-4b-fp8", **kv},
                "int4": {**int4, "quality-noise": 0.5},  # spoiled answers: fails the gate
                "int4-kvfp8": {**int4, **kv},
                "bf16-noise": {"attention-backend": "triton"},
            },
        },
    }
    probe = {
        **common,
        "name": "dry-probe",
        "canary": {"every_s": 0.3, "max_tokens": 8},
        "probe": {"concurrency": [1, 4], "warmup_s": 0.2, "measure_s": 0.8, "start_spread_s": 0.05},
        "variants": {
            "bf16": {"decode-s": "0.03"},  # TPOT 60 ms at C = 4: fails the SLO
            "fp8": {"_model": "qwen3-4b-fp8", **kv, "decode-s": "0.01"},
            "int4": {**int4, "decode-s": "0.002"},  # fastest, fewest flags — but its quality fails
            "int4-kvfp8": {**int4, **kv, "decode-s": "0.003"},
            "bf16-t07": {
                "decode-s": "0.03",
                "_sampling": {"temperature": 0.7},
                "_concurrency": [4],
                "_env": {"SESSION4_DRY_MARK": "1"},
            },
        },
    }
    # plan quality-vllm: the same fake engine answers as "vLLM" (api vllm: /v1/completions + prompt_logprobs)
    quality_exp = {
        **common,
        "name": "dry-quality-vllm",
        "engine_args": {},
        "quality": {
            **session["quality"],
            "labels": {
                "bf16": {},
                "fp8": {"_model": "qwen3-4b-fp8", **kv},
                "bf16-noise": {"attention-backend": "triton"},
                "vllm-fp8": {"_engine": {**engine, "api": "vllm"}, "_model": "qwen3-4b-fp8", **kv},
            },
        },
    }
    search = {"start": 2, "max_users": 8, "warmup_s": 0.2, "measure_s": 0.8, "rel_tol": 0}
    best = {**common, "name": "dry-best", "engine_args": {}, "canary": {"every_s": 0.3}, "search": search}
    cache_search = {"warmup_s": 0.2, "measure_s": 1}
    on = {
        **common,
        "name": "dry-cache-on",
        "engine_args": {"enable-cache-report": True},
        "search": cache_search,
    }
    off = {
        **on,
        "name": "dry-cache-off",
        "engine_args": {"enable-cache-report": True, "disable-radix-cache": True},
    }
    files = {
        "SESSION_EXP": session,
        "PROBE_EXP": probe,
        "BEST_TEMPLATE": best,
        "CACHE_ON_TEMPLATE": on,
        "CACHE_OFF_TEMPLATE": off,
        "QUALITY_EXP": quality_exp,
    }
    env = {  # dry-run sizes (real: 900 s validation, 600 s per cache run at the predicted U)
        "QUALITY_CORPUS_DIR": str(out / "corpus"),
        "VALIDATION_MEASURE_S": "1",
        "VALIDATION_MAX_U": "4",
        "VALIDATE_WARMUP_S": "0.2",  # real: 1200 s in plans one-l4-hicache-* (a 20-min warm-up)
        "CACHE_MEASURE_S": "1",
        "CACHE_MAX_U": "4",
        # plan quality-vllm: no earlier sessions on the fake engine: measure every label of the dry experiment
        # (the plan's REUSE_FROM names real runs: their n = 50 never matches the dry n = 3: nothing is reused)
        "QUALITY_MEASURE": "bf16,fp8,bf16-noise,vllm-fp8",
    }
    for key, exp in files.items():
        path = out / f"{key.lower()}.yaml"
        path.write_text(yaml.safe_dump(exp, sort_keys=False))
        env[key] = str(path)
    earlier = (
        out / "earlier-run"
    )  # a finished capacity run on the fake engine (plans that read an earlier run)
    (earlier / "configs").mkdir(parents=True, exist_ok=True)
    (earlier / "capacity-best").mkdir(exist_ok=True)
    (earlier / "configs" / "capacity-best.yaml").write_text(yaml.safe_dump(best, sort_keys=False))
    tiers = [
        {"tier": t, "c_max": 2, "r_mean_s": 1.0, "users_mean_z": 6.0}
        for t in ("strict", "standard", "relaxed")
    ]
    (earlier / "capacity-best" / "capacity.json").write_text(json.dumps({"tiers": tiers}))
    env["DRY_EARLIER_RUN"] = str(earlier)
    return env


# ---- plans ----------------------------------------------------------------------------------------------

PLANS_DIR = Path(__file__).resolve().parents[2] / "configs" / "plans"
ENGINES_DIR = Path(__file__).resolve().parents[2] / "configs" / "engines"


def engine_kind(preset: str) -> str:
    """`kind` (sglang | vllm | …) of configs/engines/<preset>.yaml: picks the venv a step stages (_lib.sh)."""
    path = ENGINES_DIR / f"{preset}.yaml"
    if not path.exists():
        known = ", ".join(sorted(p.stem for p in ENGINES_DIR.glob("*.yaml")))
        raise SystemExit(f"unknown engine preset {preset!r} (known: {known})")
    return yaml.safe_load(path.read_text())["kind"]


def load_plan(name: str) -> dict:
    from shared.config import plan_path

    path = plan_path(name, PLANS_DIR)
    if not path.exists():
        known = ", ".join(sorted(p.stem for p in PLANS_DIR.rglob("*.yaml")))
        raise SystemExit(f"unknown plan {name!r} (known: {known})")
    plan = yaml.safe_load(path.read_text())
    if plan.get("name") != name or not plan.get("steps"):
        raise SystemExit(f"{path}: needs name: {name} and a non-empty steps list")
    return plan


def plan_env(plan: dict) -> str:
    """The plan as shell for `eval`: PLAN_* vars, then each param as an env default (an env value wins)."""
    q = shlex.quote
    lines = [
        f"PLAN_STEPS={q(' '.join(plan['steps']))}",
        f"PLAN_FINAL_STEPS={q(' '.join(plan.get('final_steps') or []))}",
        f"PLAN_DRY_SKIP={q(' '.join(plan.get('dry_skip') or []))}",
        f"PLAN_GUARD={q('1' if plan.get('deadline_guard') else '0')}",
        f"PLAN_MARGIN_S={q(str(plan.get('margin_s', 600)))}",
        f'[ -n "${{SESSION_NO:-}}" ] || SESSION_NO={plan["session_no"]}',
    ]
    for key, value in (plan.get("params") or {}).items():
        lines.append(f'[ -n "${{{key}:-}}" ] || {key}={q(str(value))}; export {key}')
    return "\n".join(lines)


# ---- command line -------------------------------------------------------------------------------------


def _exp(path: Path | None) -> dict | None:
    """An experiment yaml on top of configs/base.yaml (shared.config.load_experiment); None when missing."""
    if path is None or not path.exists():
        return None
    from shared.config import load_experiment

    return load_experiment(path)


def _read(path: Path | None) -> dict | None:
    if path is None or not path.exists():
        return None
    text = path.read_text()
    return json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)


# ---- smoke (plan trtllm-l4-screen, note 22): one request + single-stream TPOT before the validation ------
SMOKE_PROMPT = "Explain in a few paragraphs why decoding a language model is limited by memory bandwidth."
SMOKE_OUT_TOKENS = 256  # long enough for a stable TPOT, short enough to cost seconds


def single_stream_stats(t_send: float, token_times: list[float] | tuple[float, ...]) -> dict:
    """TTFT and TPOT (mean gap between output tokens, first token excluded) of ONE request alone on the
    engine: the engine's best-case decode speed, comparable to the SLO tiers' TPOT (configs/slo.yaml)."""
    n = len(token_times)
    if n == 0:
        return {"out_tokens": 0, "ttft_s": None, "tpot_s": None}
    tpot = (token_times[-1] - token_times[0]) / (n - 1) if n > 1 else None
    return {
        "out_tokens": n,
        "ttft_s": round(token_times[0] - t_send, 4),
        "tpot_s": round(tpot, 5) if tpot is not None else None,
    }


def smoke_verdict(tried: dict[str, dict], models: list[str], max_tpot_s: float | None = None) -> dict:
    """smoke.json: the first model (`models` order) whose engine answered; `overrides` = the validate step's
    base (`_model` when it is not the first, i.e. the fallback; apply_base). ok False = nothing started.
    `max_tpot_s` (SMOKE_MAX_TPOT_S, plan trtllm-l40s): a single-stream TPOT above it sets ok False with a
    `gate` reason, so the validate step skips itself (one request alone is the best case: under load TPOT
    only grows, so a tier with that TPOT limit cannot pass; note 22 saw 80 ms on L4). None = no gate."""
    ok = next((m for m in models if tried.get(m, {}).get("ok")), None)
    fallback = ok is not None and ok != models[0]
    out = {
        "ok": ok is not None,
        "model": ok,
        "fallback": fallback,
        "overrides": {"_model": ok} if fallback else {},
        "tried": tried,
    }
    tpot = tried.get(ok, {}).get("tpot_s") if ok else None
    if max_tpot_s is not None and tpot is not None and tpot > max_tpot_s:
        out["ok"] = False
        out["gate"] = (
            f"single-stream TPOT {tpot:.3f} s > SMOKE_MAX_TPOT_S {max_tpot_s:.3f} s: validation skipped"
        )
    return out


def run_smoke(
    preset_name: str,
    engine_args: dict,
    models: list[str],
    out_dir: Path,
    ready_timeout_s: float = 1200,
    out_tokens: int = SMOKE_OUT_TOKENS,
    max_tpot_s: float | None = None,
) -> dict:
    """Start the engine on each model in order until one works: health, one chat answer, then one streamed
    request of exactly `out_tokens` tokens alone (TTFT / TPOT, ignore_eos honoured, usage / cached-token
    report). `max_tpot_s`: the TPOT gate of smoke_verdict.
    Writes smoke.json; never raises (the record of a failure is the result)."""
    import asyncio

    import httpx

    from cli.run import _model
    from measure.client import stream_chat
    from measure.engine import Engine
    from shared.config import CONFIG_DIR, read_yaml

    preset = read_yaml(CONFIG_DIR / "engines" / f"{preset_name}.yaml")
    tried: dict[str, dict] = {}
    for model in models:
        rec: dict = {"ok": False}
        t0 = time.time()
        try:
            path, _ = _model({"model": model})
            with Engine(
                preset,
                python=os.environ.get("ENGINE_PYTHON", sys.executable),
                model_path=path,
                port=0,
                log_path=out_dir / "smoke" / f"{model}.server.log",
                overrides=engine_args,
            ) as eng:
                eng.wait_ready(ready_timeout_s)
                rec["ready_s"] = round(time.time() - t0, 1)
                rec["chat"] = check_chat(eng.base_url)[:200]

                async def one() -> tuple:
                    async with httpx.AsyncClient(base_url=eng.base_url) as http:
                        msgs = [{"role": "user", "content": SMOKE_PROMPT}]
                        return await stream_chat(http, "default", msgs, out_tokens, {"temperature": 0})

                r, _text = asyncio.run(one())
                rec |= {"status": r.status, "cached_tok": r.cached_tok, "asked_tokens": out_tokens}
                rec |= single_stream_stats(r.t_send, r.token_times)
                rec["ok"] = r.status == "ok"
                if (
                    rec["out_tokens"] != out_tokens
                ):  # ignore_eos / min_tokens not honoured: lengths would drift
                    rec["warning"] = f"streamed {rec['out_tokens']} chunks, asked {out_tokens}"
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"[-800:]
        tried[model] = rec
        if rec["ok"]:
            break
    verdict = smoke_verdict(tried, models, max_tpot_s)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "smoke.json").write_text(json.dumps(verdict, indent=2) + "\n")
    return verdict


# ---- topo (plan dynamo-a100): is there NVLink between GPU0 and GPU1? The validate step runs only if yes ---
NVLINK_MIN_GBPS = 80.0  # copy GB/s only NVLink reaches (PCIe 4.0 x16 ~25, 5.0 x16 ~50); A100 NVLink > 100


def topo_link(topo_text: str, a: int = 0, b: int = 1) -> str | None:
    """`nvidia-smi topo -m` → the link between GPU a and GPU b ("NV12", "SYS", "PHB", "PIX", …); None when the
    matrix is missing or does not name both GPUs (gVisor printed "Failed to run topology matrix", note 19)."""
    rows = [line.split() for line in topo_text.splitlines() if line.strip()]

    def is_header(r: list[str]) -> bool:  # "\tGPU0\tGPU1\tNIC0\tCPU Affinity…": the GPU names, no row label
        return len(r) > 1 and r[0] == "GPU0" and r[1] == "GPU1"

    header = next((r for r in rows if is_header(r)), None)
    if header is None or f"GPU{b}" not in header:
        return None
    col = header.index(f"GPU{b}")
    row = next((r for r in rows if r and r[0] == f"GPU{a}" and not is_header(r)), None)
    # the header has no row label: entry k of the header is entry k + 1 of a row
    return row[col + 1] if row is not None and len(row) > col + 1 else None


def nvlink_active(status_text: str) -> dict[int, int] | None:
    """`nvidia-smi nvlink -s` → {gpu index: active links} (a link line with "GB/s"; "<inactive>" does not
    count); None when the output names no GPU (no NVLink support, or the command failed)."""
    out: dict[int, int] = {}
    gpu = None
    for line in status_text.splitlines():
        s = line.strip()
        if s.startswith("GPU ") and ":" in s:
            try:
                gpu = int(s[4 : s.index(":")])
            except ValueError:
                gpu = None
                continue
            out[gpu] = 0
        elif gpu is not None and s.startswith("Link ") and "GB/s" in s:
            out[gpu] += 1
    return out or None


def topo_verdict(topo_text: str, nvlink_text: str, probe: dict | None) -> dict:
    """topo.json: NVLink between GPU0 and GPU1? Evidence in order: the topo matrix (NV<n> = yes, any other
    link = no), else `nvlink -s` (active links on both GPUs = yes, none = no), else the probe's copy GB/s
    (>= NVLINK_MIN_GBPS both ways = yes). ok = nvlink is True; unknown (None) is not ok: the plan stops."""
    link = topo_link(topo_text)
    if link is not None:
        nv = link.startswith("NV")
        return {"ok": nv, "nvlink": nv, "source": "topo -m", "link": link}
    active = nvlink_active(nvlink_text)
    if active is not None and {0, 1} <= set(active):
        nv = active[0] > 0 and active[1] > 0
        return {"ok": nv, "nvlink": nv, "source": "nvlink -s", "active_links": active}
    gbps = (probe or {}).get("p2p_gbps") or {}
    if gbps:
        low = min(gbps.values())
        nv = low >= NVLINK_MIN_GBPS
        return {"ok": nv, "nvlink": nv, "source": f"copy GB/s (>= {NVLINK_MIN_GBPS:g})", "p2p_gbps": gbps}
    return {"ok": False, "nvlink": None, "source": "none: no topo matrix, no nvlink status, no probe"}


def matrix_variants(spec: list[dict], base_args: dict) -> list[tuple[str, dict]]:
    """DYNAMO_VARIANTS (plan dynamo-a100, step dynamo-matrix) → [(name, engine args)] in run order: each
    variant's `args` merged over VALIDATE_ENGINE_ARGS. Names must be distinct and safe as a directory name
    (validate-<name>/), so a typo fails on the laptop, not after an engine start."""
    out: list[tuple[str, dict]] = []
    for v in spec:
        name = str(v.get("name", ""))
        if not name or not all(c.isalnum() or c in "-_" for c in name) or name in {n for n, _ in out}:
            raise ValueError(f"DYNAMO_VARIANTS: bad or repeated name {name!r}")
        if set(v) - {"name", "args", "model", "replicas"}:
            raise ValueError(
                f"DYNAMO_VARIANTS: only name + args (+ model, replicas) per variant, got {sorted(v)}"
            )
        out.append((name, {**base_args, **(v.get("args") or {})}))
    if not out:
        raise ValueError("DYNAMO_VARIANTS: no variant")
    return out


def matrix_models(spec: list[dict]) -> dict[str, str | None]:
    """DYNAMO_VARIANTS → {name: model}: a variant's optional `model` (a configs/models.yaml key, e.g. qwen3-4b
    for the bf16 checkpoint, plan l40s-box-kv-dtype) becomes VALIDATE_MODEL for that variant only; None = the
    plan's VALIDATE_MODEL or the reused config's model. An unknown key fails on the laptop."""
    from shared.config import CONFIG_DIR, read_yaml

    known = read_yaml(CONFIG_DIR / "models.yaml")
    out: dict[str, str | None] = {}
    for v in spec:
        model = v.get("model")
        if model is not None and model not in known:
            raise ValueError(f"DYNAMO_VARIANTS: unknown model {model!r} (configs/models.yaml)")
        out[str(v.get("name", ""))] = model
    return out


def matrix_replicas(spec: list[dict], base_replicas: dict | None) -> dict[str, dict | None]:
    """DYNAMO_VARIANTS → {name: VALIDATE_REPLICAS of that arm} (plan l40s-box-routing: arms differ by router
    only): a variant's `replicas` merged over the plan's VALIDATE_REPLICAS, checked like it (a bad arm fails
    on the laptop); None for a variant without `replicas` (VALIDATE_REPLICAS stays as it is)."""
    matrix_variants(spec, {})  # names and keys checked once, the same way
    out: dict[str, dict | None] = {}
    for v in spec:
        if "replicas" not in v:
            out[v["name"]] = None
            continue
        merged = {**(base_replicas or {}), **(v["replicas"] or {})}
        replica_settings(merged)
        out[v["name"]] = merged
    return out


# ---- resume after a preemption (Modal restarts the same input; run_plan.sh with BENCH_RESUME=1) ------------
# The run dir on the Volume keeps resume.json = {launch_id, first_start, hours, restarts, restarted_at}. The
# SAME launch id again = a restart of the same launch (Modal re-invokes with the same arguments): the clock is
# NOT restarted (the --hours cap stays a cost cap for the whole run), steps already ok are skipped. Another
# launch id (`cli.py session --id <same>` by hand) = a new launch: new clock, the steps' .done markers resume
# as before.
RESUME_FILE = "resume.json"


def steps_ok(text: str) -> list[str]:
    """Steps of steps.txt whose LAST line says `ok` (in first-seen order); other lines are ignored."""
    last: dict[str, str] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            last[parts[0]] = parts[1]
    return [s for s, status in last.items() if status == "ok"]


def resume_skip(text: str, plan_steps: list[str], final_steps: list[str]) -> list[str]:
    """Plan steps to skip on a restart: ok in steps.txt and not final (report / push read the end state)."""
    ok = set(steps_ok(text))
    return [s for s in plan_steps if s in ok and s not in final_steps]


def complete_levels(levels_dir: Path) -> dict[int, dict[str, float]]:
    """Finished single-seed levels (levels/U=<n>.json + its parquet; the json is written LAST):
    {U: attainment}. A level cut mid-way (no json, truncated json, no data file) and seeded samples (confirm /
    repeats) are left out: cli.run measures the missing ones again and reads the finished ones from disk."""
    out: dict[int, dict[str, float]] = {}
    for p in sorted(levels_dir.glob("U=*.json")) if levels_dir.is_dir() else []:
        try:
            info = json.loads(p.read_text())
            users, att = int(info["users"]), {t: float(a) for t, a in info["attainment"].items()}
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
        if "seed" in info or not p.with_suffix(".parquet").exists():
            continue
        out[users] = att
    return dict(sorted(out.items()))


def resume_state(prev: dict | None, launch_id: str, now: float, hours: float) -> dict:
    """resume.json after this entry: a new launch starts the clock, the same launch adds one restart."""
    if not prev or prev.get("launch_id") != launch_id:
        return {"launch_id": launch_id, "first_start": now, "hours": hours, "restarts": 0, "restarted_at": []}
    return {**prev, "restarts": int(prev["restarts"]) + 1, "restarted_at": [*prev["restarted_at"], now]}


def resume_deadline(state: dict) -> float:
    """First start + the cap: the same for every restart of a launch."""
    return float(state["first_start"]) + float(state["hours"]) * 3600


def resume_left_min(state: dict, now: float) -> float:
    """Minutes left of the cap = cap − wall time since the first start (never negative)."""
    return max(0.0, round((resume_deadline(state) - now) / 60))


def resume_init(
    session_dir: Path,
    launch_id: str,
    hours: float,
    plan_steps: list[str],
    final_steps: list[str],
    now: float | None = None,
) -> dict[str, str]:
    """run_plan.sh's resume decision as shell values; writes resume.json (not when the run is DONE)."""
    now = time.time() if now is None else now
    path = session_dir / RESUME_FILE
    prev = _read(path) if path.exists() else None
    if (session_dir / "DONE").exists():
        return {"RESUME_ALREADY_DONE": "1"}
    state = resume_state(prev, launch_id, now, hours)
    session_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2) + "\n")
    resumed = state["restarts"] > 0
    steps_txt = session_dir / "steps.txt"
    text = steps_txt.read_text() if resumed and steps_txt.exists() else ""
    levels = complete_levels(session_dir / "validate" / "levels") if resumed else {}
    return {
        "RESUME_ALREADY_DONE": "0",
        "BENCH_RESUMED": "1" if resumed else "0",
        "BENCH_RESTARTS": str(state["restarts"]),
        "SESSION_DEADLINE": str(int(resume_deadline(state))),
        "RESUME_LEFT_MIN": f"{resume_left_min(state, now):.0f}",
        "RESUME_SKIP": " ".join(resume_skip(text, plan_steps, final_steps)),
        "RESUME_LEVELS": " ".join(str(u) for u in levels),
    }


def _session_deadline() -> float | None:
    v = os.environ.get("SESSION_DEADLINE")
    return float(v) if v else None


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("configs")
    c.add_argument("--winner", type=Path, required=True)
    c.add_argument("--probe-exp", type=Path, required=True)
    c.add_argument("--template", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    q = sub.add_parser("quality-f7")
    q.add_argument("--f7", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--n-prompts", type=int, default=200)
    q.add_argument(
        "--prompts-file", type=Path, help="one prompt per line (dry run); default: the real corpus"
    )
    f = sub.add_parser("fp8-ok")
    f.add_argument("quality_json", type=Path)
    v = sub.add_parser("validate")
    v.add_argument("--capacity-json", type=Path, required=True)
    v.add_argument("--experiment", type=Path, required=True)
    v.add_argument("--out", type=Path, required=True)
    v.add_argument("--tier", default="standard")
    v.add_argument("--measure-s", type=float, default=VALIDATION_MEASURE_S)
    v.add_argument("--max-users", type=int, help="clamp U (dry run only)")
    v.add_argument(
        "--warmup-s", type=float, help="seconds of load before each level's window (VALIDATE_WARMUP_S)"
    )
    v.add_argument("--users", help="comma-separated user counts (default: the predicted U alone)")
    v.add_argument(
        "--engine-args", help="flags merged over the experiment's, as JSON: '{\"chunked-prefill-size\": 256}'"
    )
    v.add_argument(
        "--engine",
        help="engine preset (configs/engines/<name>.yaml) replacing the experiment's; --engine-args are then "
        "its only flags beyond the preset's (not merged over the old engine's)",
    )
    v.add_argument(
        "--search",
        help='VALIDATE_SEARCH JSON: find the max U: {"start": 1350, "max_users": 4096, "rel_tol": 0.05, '
        '"tiers": ["standard", "relaxed"], "known": {"450": {"standard": 1.0}}, "confirm": true, '
        '"below_start": false}',
    )
    v.add_argument(
        "--repeats",
        help='VALIDATE_REPEATS JSON: each level once per seed: {"levels": [260, 560], "seeds": [1, 2, 3]}',
    )
    v.add_argument("--lora", help='VALIDATE_LORA JSON: {"rank": 16, "n": 16, "dist": "zipf", "s": 1.0}')
    v.add_argument("--lora-root", default="~/loras", help="adapters at <root>/r<rank>/a<i>")
    v.add_argument(
        "--lora-kind", choices=["sglang", "vllm"], help="LoRA flags / request style (default: engine's)"
    )
    v.add_argument("--base", type=Path, help="lora-base.json of the LoRA preflight: its base's overrides")
    v.add_argument(
        "--replicas",
        help='VALIDATE_REPLICAS JSON, n engines (one per GPU) behind the router: {"n": 2, "policy": "x"}',
    )
    v.add_argument(
        "--workers",
        type=int,
        help="VALIDATE_WORKERS: load-generator processes (default 1 = one process, as every earlier run)",
    )
    v.add_argument(
        "--model", help="VALIDATE_MODEL: a configs/models.yaml key replacing the experiment's model"
    )
    v.add_argument(
        "--sidecar",
        help='VALIDATE_SIDECAR JSON (object or list), other models on the same GPU: {"model": '
        '"qwen3-embedding-0.6b", "mem_fraction": 0.12, "rate_per_s": 2.0, "input_tokens": 512}',
    )
    v.add_argument(
        "--workload", help="VALIDATE_WORKLOAD: a workload spec replacing the experiment's (note 28)"
    )
    v.add_argument(
        "--telemetry",
        help='VALIDATE_TELEMETRY: "1" (defaults), "0" (off) or JSON {"interval_s": 1, "noise_gate": true}: '
        "per-second nvidia-smi + process CPU / RSS + noise gate (cli.run `telemetry`)",
    )
    dw = sub.add_parser(
        "dry-workload", help="VALIDATE_WORKLOAD for the fake engine: think time fixed (dry run)"
    )
    dw.add_argument("spec", type=Path)
    dw.add_argument("--out", type=Path, required=True)
    lp = sub.add_parser("lora-preflight", help="FP8 + LoRA answers? else the next base → lora-base.json")
    lp.add_argument("--experiment", type=Path, required=True)
    lp.add_argument("--engine-args", help="flags merged over the experiment's (JSON), as in validate")
    lp.add_argument(
        "--engine",
        help="engine preset replacing the experiment's (as in validate): --engine-args are its flags",
    )
    lp.add_argument(
        "--lora-kind", choices=["sglang", "vllm"], help="LoRA flags / request style (default: engine's)"
    )
    lp.add_argument("--lora", required=True, help='{"rank": 16, "n": 4}: adapters loaded and asked')
    lp.add_argument("--lora-root", required=True)
    lp.add_argument("--bases", required=True, help='ordered: {"fp8": {}, "bf16": {"_model": "qwen3-4b"}}')
    lp.add_argument("--out", type=Path, required=True)
    lp.add_argument("--ready-timeout-s", type=float, default=600)
    lb = sub.add_parser("lora-base", help="lora-base.json → shell: LORA_BASE=<name|none> LORA_FALLBACK=0|1")
    lb.add_argument("verdict", type=Path)
    ls = sub.add_parser("lora-spec", help="VALIDATE_LORA JSON → '<rank> <n> <bf16 model dir>' (adapter step)")
    ls.add_argument("spec")
    p = sub.add_parser("preflight")
    p.add_argument("--session-exp", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--help-file", type=Path, help="sglang --help output (flags check); none in a dry run")
    q = sub.add_parser("quality")
    q.add_argument("--session-exp", type=Path, required=True)
    q.add_argument("--preflight", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True, help="quality dir: raw/<label>.jsonl + labels.json")
    q.add_argument("--corpus-dir", type=Path, help="default: data/corpus")
    q.add_argument("--reserve-min", type=float, default=0, help="minutes to keep for the later steps")
    q.add_argument("--only", help="comma-separated labels to measure (the others must be reused raw files)")
    qc = sub.add_parser(
        "quality-check",
        help="engine mode: reused raw files complete + same n / seed? (exit 1 = stop, no GPU)",
    )
    qc.add_argument("--session-exp", type=Path, required=True)
    qc.add_argument("--raw-dir", type=Path, required=True)
    qc.add_argument("--measure", required=True, help="comma-separated labels measured in this run")
    lk = sub.add_parser("label-kind", help="engine kind of the labels to measure (picks the venv to stage)")
    lk.add_argument("--session-exp", type=Path, required=True)
    lk.add_argument("--labels", required=True, help="comma-separated quality labels")
    g = sub.add_parser("gate")
    g.add_argument("--session-exp", type=Path, required=True)
    g.add_argument("--scores", type=Path, required=True, help="report/quality.json of `cli.quality score`")
    g.add_argument("--out", type=Path, required=True)
    pc = sub.add_parser("probe-config")
    pc.add_argument("--probe-exp", type=Path, required=True)
    pc.add_argument("--session-exp", type=Path, required=True)
    pc.add_argument("--preflight", type=Path, required=True)
    pc.add_argument("--out", type=Path, required=True)
    al = sub.add_parser("allowed")
    al.add_argument("--probe-exp", type=Path, required=True)
    al.add_argument("--session-exp", type=Path, required=True)
    al.add_argument("--gate", type=Path, required=True)
    b = sub.add_parser("best-config")
    b.add_argument("--winner", type=Path, required=True)
    b.add_argument("--probe-exp", type=Path, required=True)
    b.add_argument("--template", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("cache-configs")
    c.add_argument("--best-exp", type=Path, required=True)
    c.add_argument("--capacity-json", type=Path, required=True)
    c.add_argument("--on", type=Path, required=True)
    c.add_argument("--off", type=Path, required=True)
    c.add_argument("--preflight", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--measure-s", type=float, default=CACHE_MEASURE_S)
    c.add_argument("--max-users", type=int, help="cap U (a run must fit; dry run: tiny)")
    c.add_argument("--fallback-users", type=int, default=SESSION3_STANDARD_USERS)
    t = sub.add_parser("time-left", help="exit 1 when the session deadline leaves too little time")
    t.add_argument("--step", required=True, choices=sorted({*BACKENDS_STEP_MIN, *QUANT_STEP_MIN}))
    t.add_argument(
        "--plan", choices=["backends", "quant-cache"], help="default: $PLAN (quant-cache if unset)"
    )
    t.add_argument("--reserve-min", type=float, default=0, help="minutes to keep for the later steps")
    pe = sub.add_parser(
        "plan-env", help="print configs/plans/<family>/<plan>.yaml as shell (steps, params as env defaults)"
    )
    pe.add_argument("plan")
    ek = sub.add_parser("engine-kind", help="print the kind (sglang | vllm | trtllm | dynamo) of a preset")
    ek.add_argument("preset")
    sm = sub.add_parser(
        "smoke", help="one request + single-stream TPOT per model until one works → smoke.json"
    )
    sm.add_argument("--engine", required=True, help="engine preset (configs/engines/<name>.yaml)")
    sm.add_argument("--engine-args", help="flags merged over the preset (JSON)")
    sm.add_argument("--models", required=True, help="comma-separated configs/models.yaml keys, in order")
    sm.add_argument("--out", type=Path, required=True)
    sm.add_argument("--ready-timeout-s", type=float, default=1200)
    sm.add_argument(
        "--max-tpot-s", type=float, help="single-stream TPOT gate: above it smoke.json says ok false"
    )
    so = sub.add_parser("smoke-ok", help="exit 0 when smoke.json says an engine answered, else 1")
    so.add_argument("smoke_json", type=Path)
    tp = sub.add_parser("topo", help="NVLink GPU0-GPU1? topo -m / nvlink -s / link probe → topo.json")
    tp.add_argument("--topo", type=Path, required=True, help="`nvidia-smi topo -m` output")
    tp.add_argument("--nvlink", type=Path, required=True, help="`nvidia-smi nvlink -s` output")
    tp.add_argument("--probe", type=Path, help="link_probe.py output (its LINK <json> line)")
    tp.add_argument("--out", type=Path, required=True)
    to = sub.add_parser("topo-ok", help="exit 0 when topo.json says NVLink, else 1")
    to.add_argument("topo_json", type=Path)
    mv = sub.add_parser(
        "matrix-variants",
        help="DYNAMO_VARIANTS JSON → '<name>\\t<engine args JSON>\\t<model|empty>[\\t<replicas JSON>]' lines",
    )
    mv.add_argument("spec")
    mv.add_argument("--base-args", default="", help="VALIDATE_ENGINE_ARGS (JSON), merged under each variant")
    mv.add_argument(
        "--base-replicas", default="", help="VALIDATE_REPLICAS (JSON), merged under a variant's `replicas`"
    )
    be = sub.add_parser("best-case-engines", help="BEST_CASE JSON -> '<name> <kind>' per entry")
    be.add_argument("spec")
    sc = sub.add_parser("side-channel-engines", help="SIDE_CHANNEL JSON -> '<name> <kind>' per entry")
    sc.add_argument("spec")
    ru = sub.add_parser("reuse", help="seed quality raw / probe rows from earlier runs (REUSE_FROM)")
    ru.add_argument("what", choices=["quality", "probe"])
    ru.add_argument("--from", dest="sources", required=True, help="comma-separated earlier run dirs")
    ru.add_argument("--exp", type=Path, required=True, help="session exp (quality) or probe config (probe)")
    ru.add_argument("--session-dir", type=Path, required=True)
    ru.add_argument("--skip", default="", help="quality: comma-separated labels to measure afresh")
    dc = sub.add_parser("dry-configs", help="write the fake-engine experiments; print them as shell exports")
    dc.add_argument("--out", type=Path, required=True)
    d = sub.add_parser("deadline", help="print SESSION_DEADLINE − reserve (nothing when no deadline)")
    d.add_argument("--reserve-min", type=float, required=True)
    rs = sub.add_parser(
        "resume-init",
        help="restart after a preemption? → shell: deadline from the first start, steps to skip",
    )
    rs.add_argument("--session-dir", type=Path, required=True)
    rs.add_argument("--launch-id", required=True, help="same id = a restart of the same launch")
    rs.add_argument("--hours", type=float, required=True, help="the run's cost cap (whole run, all restarts)")
    rs.add_argument("--steps", required=True, help="the plan's steps, space-separated")
    rs.add_argument("--final-steps", default="", help="never skipped (report, push)")
    a = ap.parse_args(argv)

    if a.cmd == "configs":
        cfgs = build_configs(
            json.loads(a.winner.read_text()),
            _exp(a.probe_exp),
            _exp(a.template),
        )
        a.out.mkdir(parents=True, exist_ok=True)
        for name in ("capacity-best", "capacity-best-fp8"):
            (a.out / f"{name}.yaml").write_text(yaml.safe_dump(cfgs[name], sort_keys=False))
        (a.out / "f7.json").write_text(json.dumps(cfgs["f7"], indent=2) + "\n")
        (a.out / "best.env").write_text(env_lines(cfgs["env"]))
    elif a.cmd == "quality-f7":
        r = run_quality_soft(
            json.loads(a.f7.read_text()), a.out, n_prompts=a.n_prompts, prompts_file=a.prompts_file
        )
        print(json.dumps({"ok": r["ok"], "within_noise": r["within_noise"]}))
    elif a.cmd == "fp8-ok":
        try:
            ok = fp8_ok(a.quality_json)
        except Exception as e:  # unreadable verdict: FP8 off, but say so loudly (exit 2, not the quiet 1)
            print(f"WARNING: fp8-ok crashed ({e!r}); FP8 stays off", file=sys.stderr)
            sys.exit(2)
        print("fp8 within noise" if ok else "fp8 NOT within noise (or no verdict)")
        sys.exit(0 if ok else 1)
    elif a.cmd == "validate":
        exp, levels = build_validation(
            _exp(a.experiment),
            json.loads(a.capacity_json.read_text()),
            a.tier,
            a.measure_s,
            a.max_users,
            [int(x) for x in a.users.split(",") if x.strip()] if a.users else None,
            json.loads(a.engine_args) if a.engine_args else None,
            json.loads(a.lora) if a.lora else None,
            a.lora_root,
            (_read(a.base) or {}).get("overrides") if a.base else None,
            a.engine,
            json.loads(a.search) if a.search else None,
            json.loads(a.repeats) if a.repeats else None,
            a.lora_kind,
            json.loads(a.replicas) if a.replicas else None,
            a.workers,
            a.model,
            json.loads(a.sidecar) if a.sidecar else None,
            a.workload,
            a.warmup_s,
            telemetry=a.telemetry,
        )
        if levels[-1] <= 0:
            sys.exit("predicted U is 0: nothing to validate")
        a.out.write_text(yaml.safe_dump(exp, sort_keys=False))
        print(",".join(map(str, levels)))

    elif a.cmd == "dry-workload":
        a.out.write_text(yaml.safe_dump(dry_workload(a.spec.read_text()), sort_keys=False))
        print(a.out)
    elif a.cmd == "best-case-engines":
        from measure.best_case import parse_spec

        for e in parse_spec(json.loads(a.spec)).engines:
            print(e["name"], engine_kind(e["engine"]))
    elif a.cmd == "side-channel-engines":
        from measure.side_channel import parse_spec as side_spec

        for e in side_spec(json.loads(a.spec)).engines:
            print(e["name"], engine_kind(e["engine"]))
    elif a.cmd == "lora-preflight":
        exp = _exp(a.experiment)
        kind = a.lora_kind or lora_engine_kind(exp, a.engine)
        if a.engine:  # another engine: its own flags only (the experiment's are the old engine's)
            exp = {**exp, "engine": a.engine, "engine_args": json.loads(a.engine_args or "{}")}
        elif a.engine_args:
            exp = {**exp, "engine_args": {**(exp.get("engine_args") or {}), **json.loads(a.engine_args)}}
        v = run_lora_preflight(
            exp, json.loads(a.bases), json.loads(a.lora), a.lora_root, a.out, a.ready_timeout_s, kind
        )
        why = "first choice" if not v["fallback"] else "FALLBACK, the first base failed"
        print(f"LoRA base: {v['base']} ({why})" if v["base"] else "LoRA base: NONE served LoRA")
    elif a.cmd == "lora-base":
        print(lora_base_shell(_read(a.verdict) or {}))
    elif a.cmd == "lora-spec":
        from cli.run import _model

        spec = json.loads(a.spec)
        print(spec["rank"], spec["n"], _model({"model": spec.get("model", "qwen3-4b")})[0])
    elif a.cmd == "preflight":
        a.out.mkdir(parents=True, exist_ok=True)
        help_text = a.help_file.read_text() if a.help_file and a.help_file.exists() else None
        r = run_preflight(_exp(a.session_exp), a.out, help_text)
        print(json.dumps({k: r[k] for k in ("int4_ok", "hicache_ok", "generate_ok", "errors")}, indent=2))
    elif a.cmd == "quality":
        dl = deadline_for(_session_deadline(), a.reserve_min + QUANT_MARGIN_MIN)
        only = [x for x in a.only.split(",") if x] if a.only else None
        r = run_quality_pack(_exp(a.session_exp), _read(a.preflight), a.out, a.corpus_dir, dl, only)
        print(json.dumps(r, indent=2))
        sys.exit(1 if any(v["status"] == "error" for v in r.values()) else 0)
    elif a.cmd == "quality-check":
        problems = check_quality_inputs(
            _exp(a.session_exp), a.raw_dir, [x for x in a.measure.split(",") if x]
        )
        for p in problems:
            print(f"[quality-check] PROBLEM: {p}", file=sys.stderr)
        print("[quality-check] ok" if not problems else f"[quality-check] {len(problems)} problem(s): stop")
        sys.exit(1 if problems else 0)
    elif a.cmd == "label-kind":
        print(measured_kind(_exp(a.session_exp), [x for x in a.labels.split(",") if x]))
    elif a.cmd == "gate":
        from quality.score import gate_all

        cfg = _exp(a.session_exp)["quality"]
        scores = _read(a.scores)["labels"]
        ref, noise = cfg.get("reference", "bf16"), cfg.get("noise")
        gate = gate_all(scores, ref, noise if noise in scores else None)
        a.out.write_text(json.dumps(gate, indent=2) + "\n")
        for label, v in gate.items():
            print(f"{label}: {'PASS' if v['pass'] else 'FAIL'} {'; '.join(v['reasons'])}")
    elif a.cmd == "probe-config":
        probe, session = _exp(a.probe_exp), _exp(a.session_exp)
        pre = _read(a.preflight) or {}
        bad = failed_keys(pre, (session.get("preflight") or {}).get("engines") or {})
        probe["variants"], dropped = drop_failed(probe["variants"], bad)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(yaml.safe_dump(probe, sort_keys=False))
        print(f"dropped (weights / KV failed the preflight): {dropped}" if dropped else "all variants kept")
    elif a.cmd == "allowed":
        probe, cfg = _exp(a.probe_exp), _exp(a.session_exp)["quality"]
        gate = _read(a.gate)
        if gate is None:
            print("no quality gate: only reference-weight variants may win", file=sys.stderr)
        ok = allowed_variants(
            probe["variants"], cfg["labels"], cfg.get("reference", "bf16"), cfg.get("noise"), gate
        )
        print(",".join(ok))
    elif a.cmd == "best-config":
        winner = _read(a.winner)["variant"]
        exp, env = best_config(winner, _exp(a.probe_exp), _exp(a.template))
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "capacity-best.yaml").write_text(yaml.safe_dump(exp, sort_keys=False))
        (a.out / "best.env").write_text(env_lines(env))
        print(f"capacity-best.yaml: winner {winner}")
    elif a.cmd == "cache-configs":
        best = _exp(a.best_exp)
        users = standard_users(_read(a.capacity_json))
        source = str(a.capacity_json)
        if users is None:
            users, source = a.fallback_users, f"session-3 fallback ({a.fallback_users})"
        if a.max_users:
            users = min(users, a.max_users)
        pre = _read(a.preflight) or {}
        cfgs = cache_configs(
            best, {"on": _exp(a.on), "off": _exp(a.off)}, users, pre.get("hicache_ok", False), a.measure_s
        )
        a.out.mkdir(parents=True, exist_ok=True)
        for name, exp in cfgs.items():
            (a.out / f"{name}.yaml").write_text(yaml.safe_dump(exp, sort_keys=False))
        print(f"U={users} (from {source}): {' '.join(cfgs)}")
    elif a.cmd == "time-left":
        plan = a.plan or os.environ.get("PLAN", "")
        if plan == "backends":
            deadline = _session_deadline()
            why = skip_reason(time.time(), deadline, BACKENDS_STEP_MIN[a.step])
        else:
            why = skip_reason(
                time.time(), _session_deadline(), QUANT_STEP_MIN[a.step] + a.reserve_min, QUANT_MARGIN_MIN
            )
        if why:
            print(f"{a.step} {why}")
        sys.exit(1 if why else 0)
    elif a.cmd == "plan-env":
        print(plan_env(load_plan(a.plan)))
    elif a.cmd == "engine-kind":
        print(engine_kind(a.preset))
    elif a.cmd == "smoke":
        engine_kind(a.engine)  # unknown preset → clear error before any engine start
        v = run_smoke(
            a.engine,
            json.loads(a.engine_args) if a.engine_args else {},
            [m.strip() for m in a.models.split(",") if m.strip()],
            a.out,
            a.ready_timeout_s,
            max_tpot_s=a.max_tpot_s,
        )
        print(json.dumps({k: v.get(k) for k in ("ok", "model", "fallback", "gate")}))
        for m, r in v["tried"].items():
            print(f"[smoke] {m}: " + json.dumps({k: x for k, x in r.items() if k != "chat"}))
    elif a.cmd == "smoke-ok":
        sys.exit(0 if (_read(a.smoke_json) or {}).get("ok") else 1)
    elif a.cmd == "topo":

        def text(p: Path | None) -> str:
            return p.read_text(errors="replace") if p and p.exists() else ""

        line = next((x for x in text(a.probe).splitlines() if x.startswith("LINK ")), "")
        v = topo_verdict(text(a.topo), text(a.nvlink), json.loads(line[5:]) if line else None)
        if line:
            v["probe"] = json.loads(line[5:])
        a.out.write_text(json.dumps(v, indent=2) + "\n")
        print(json.dumps({k: v[k] for k in ("ok", "nvlink", "source")}))
    elif a.cmd == "topo-ok":
        sys.exit(0 if (_read(a.topo_json) or {}).get("ok") else 1)
    elif a.cmd == "matrix-variants":
        spec = json.loads(a.spec)
        models = matrix_models(spec)
        reps = matrix_replicas(spec, json.loads(a.base_replicas or "{}"))
        for name, args in matrix_variants(spec, json.loads(a.base_args or "{}")):
            if reps[name] is None:  # three columns, an empty model = the plan's VALIDATE_MODEL
                print(f"{name}\t{json.dumps(args)}\t{models[name] or ''}")
            else:  # bash `read` collapses empty tab-separated fields: "-" holds the model's place
                print(f"{name}\t{json.dumps(args)}\t{models[name] or '-'}\t{json.dumps(reps[name])}")
    elif a.cmd == "reuse":
        sources = [Path(x) for x in a.sources.split(",") if x.strip()]
        missing = [str(x) for x in sources if not x.is_dir()]
        if missing:
            print(f"[reuse] not found (ignored): {missing}", file=sys.stderr)
        sources = [x for x in sources if x.is_dir()]
        exp = _exp(a.exp)
        if a.what == "quality":
            rec = reuse_quality(exp, sources, a.session_dir / "quality", [x for x in a.skip.split(",") if x])
        else:
            rec = reuse_probe(exp, sources, a.session_dir / "probe")
        _record_reuse(a.session_dir, a.what, rec)
        for k, v in rec.items():
            what = f"REUSED from {v['from']}" if v.get("from") else f"measure ({v['why']})"
            print(f"[reuse] {a.what} {k}: {what}")
    elif a.cmd == "dry-configs":
        for key, value in write_dry_configs(a.out).items():
            print(f"export {key}={shlex.quote(value)}")
    elif a.cmd == "deadline":
        dl = deadline_for(_session_deadline(), a.reserve_min)
        if dl is not None:
            print(int(dl))
    elif a.cmd == "resume-init":
        out = resume_init(a.session_dir, a.launch_id, a.hours, a.steps.split(), a.final_steps.split())
        print(env_lines(out))


if __name__ == "__main__":
    main()

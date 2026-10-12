# 08 — GPU session #6: multi-LoRA on the FP8 winner (one L4)

*2026-10-10 12:18–13:20, plans 3–8 of ONE Lightning start (after #4h / #4i, note 07 §10) · runs
`results/runs/20261010-1142_session6{a..f}_*` · method as #4d–#4i: U = 450, real think time, 10 min, chunk 256.*

Question: what does serving random LoRA adapters (same compute as trained ones) cost, by rank, by number of
adapters and by popularity (Zipf s = 1 vs uniform)? Each simulated user keeps one adapter for its session.

## 1. Preflight (#6a): FP8 + LoRA works

The FP8 winner (flashinfer, mixed chunk, FP8 KV, chunk 256) started with 4 × r16 adapters in 51 s and every adapter
answered → no bf16 fallback; the five runs use FP8. SGLang picked `lora_backend = csgmv` (chunked SGMV kernels).

## 2. Results

| U = 450 | standard | relaxed | TTFT miss / p90 | TPOT miss / p50 | queue p90 |
|---|---|---|---|---|---|
| #4i no LoRA (same day, chunk 256 + lpm) | **0.79** | 0.92 | 17 % / 2.10 s | 8 % / 29 ms | 3 |
| #6b r16 × 1, Zipf | 0.65 | 0.88 | 28 % / 3.26 s | 17 % / 32 ms | 6 |
| #6c r16 × 16, Zipf | 0.64 | 0.87 | 31 % / 3.63 s | 18 % / 32 ms | 7 |
| #6d r16 × 64, Zipf | 0.64 | 0.86 | 30 % / 4.81 s | 16 % / 32 ms | |
| #6e **r64** × 16, Zipf | 0.56 | 0.83 | 36 % / 4.17 s | 25 % / 35 ms | |
| #6f r16 × 64, **uniform** | 0.56 | 0.84 | 38 % / 4.61 s | 17 % / 34 ms | |

No failed request in any run. Zipf, n = 64: 61 adapters used, the top 8 take 58 % of users; uniform: all 64, top 8 = 21 %.

```
 every LoRA'd linear layer (q/k/v/o × 36):  y = W·x  +  B·(A·x)      extra work ∝ tokens × rank
   prefill: thousands of tokens per request → much extra → queue p90 3 → 6–7 → TTFT misses 17 → 28–31 %
   decode:  1 token per request             → little extra (21 → 20–21 ms at 1 running)
 LoRA on at all          0.79 → 0.65   (−14 pt, the main cost)
 1 → 16 → 64 adapters    0.65 → 0.64 → 0.64   (Zipf keeps the hot adapters in the 8 GPU slots)
 rank 16 → 64            0.64 → 0.56   (4× the extra matmul: TPOT misses 18 → 25 % too)
 Zipf → uniform (n 64)   0.64 → 0.56   (slots miss → adapter loads / slot waits → TTFT only; TPOT unchanged)
```

- The cost of multi-LoRA here is the LoRA math on the prefill-heavy mix, not the number of adapters. Rank and
  popularity matter; adapter count under Zipf does not.
- The comparison point is #4i (same day). Against #4e (0.84) the LoRA cost would read −19 pt; see note 07 §10 on
  the day-to-day spread.

## 3. Mechanism (SGLang code, read on the Studio)

```
 --enable-lora → qkv_proj / o_proj wrapped in *WithLoRA (lora/layers.py): base quant matmul, then
   run_lora_a_sgemm (x·A) + run_lora_b_sgemm (·B, added to the output) — one segmented GEMM per batch,
   each token segment with its request's adapter
 adapters: all in CPU memory; max-loras-per-batch GPU slots (here min(8, n + 1)); a batch holds at most that many
   distinct adapters; a missing one is loaded (LRU eviction), requests may wait for a slot
```

## 4. Next

- Same-day control (chunk 256, no flags) to size the spread; `--lora-backend triton` and `--max-lora-chunk-size`
  vs csgmv; `--enable-lora-overlap-loading` for the uniform case.
- One-GPU prefill / decode separation: `--enable-pdmux` (SM partition via green contexts) — to check on L4.

## 5. LoRA capacity at the knee (session 13; plans, results in §7)

Why: §2 was measured only at U = 450, already above capacity. The company question is **how many users multi-LoRA
costs**. Merging a LoRA into the weights (one dedicated model per department) has no LoRA overhead, so
**no-LoRA capacity vs multi-LoRA capacity = the price of multi-LoRA vs dedicated merged models**.

```
 plan             adapters                     U              compare with (no LoRA, same engine: FP8, chunk 256)
 lora-cap-a  13a  r16 x 16, Zipf (realistic)   150 225 300    8a std 0.898 / 0.956 @ 150 / 225, 4e 0.86 @ 300
 lora-cap-b  13b  r64 x 16, Zipf               150 225        (+ 12a @ 260, 3 seeds; 4e 0.84 @ 450)
 lora-cap-c  13c  r16 x 64, uniform (churn)    150 225
 lora-tune-slots 13d  as c, 16 GPU slots       225            lora-cap-c @ 225 (8 slots)
 run: make session VENDOR=lightning PLAN=lora-cap-a,lora-cap-b,lora-cap-c,lora-tune-slots SESSION_NO=13a,13b,13c,13d
      8 level-runs x ~12.5 min + 4 engine starts ~3 min ≈ 1.9 h ≈ 1.5 credits (plan caps sum 2.9 h)
```

How to read it: per plan take the **largest U with standard >= 0.90**; "users lost" = no-LoRA value minus that one
(no-LoRA: standard 0.898 @ 150, 0.956 @ 225, 0.86 @ 300, so its edge is U ~150-260; see note 10-11). Single seed, no
noise control (~±2 pt): a gap under ~3 pt is not a result. Levels are coarse (150 / 225 / 300): the answer is a
bracket, e.g. "r16 Zipf holds 150 but not 225". Expect cap-b and cap-c below cap-a (rank and churn, §2).
FP8 + LoRA is already known to work (§1), so these plans skip the preflight (no `LORA_BASE_FROM`).

Tuning knobs checked against SGLang v0.5.20 source:
- `--max-loras-per-batch 16` (lora-tune-slots): slot pool = slots x rank x 1.5 MB = 0.38 GB at r16 (0.19 GB at 8),
  ~1 % of the 24 GB card next to FP8 weights and KV: fine. 16 slots also fit 16 distinct adapters in one batch.
- `--enable-lora-overlap-loading` (13d as first planned) **dropped, cannot work with 64 adapters**: it exists at 0.5.20
  (`arg_groups/fields/lora.py`) but `arg_groups/lora_hook.py` asserts that `--max-loaded-loras` is set and
  `<= 2 x --max-loras-per-batch` (16 at 8 slots), and `len(lora_paths) <= max_loaded_loras`; 64 adapters registered at
  start break both. Only 16 adapters (8 slots) or 32 (16 slots, with `--max-loaded-loras 32`) could use it, which is
  another experiment than lora-cap-c.

## 6. The same study on vLLM 0.30.0 (plans `lora-vllm-preflight` #14a, `lora-cap-vllm` #14b)

Read in the vLLM v0.30.0 source (GitHub tag, 2026-10-12); the runs are in §7.

```
                    SGLang (#6)                          vLLM 0.30.0
 serve adapters     --lora-paths a0=P0 a1=P1 …           --lora-modules a0=P0 a1=P1 …   (or one JSON per adapter)
 GPU slots          --max-loras-per-batch (min(8,n+1))   --max-loras (min(8,n): base-only requests take no slot)
 CPU cache          all adapters                         --max-cpu-loras (default = max-loras; LRU) → we set max(n, slots)
 rank               --max-lora-rank R                    --max-lora-rank R, only {1,8,16,32,64,128,256,320,512}
 request            sampling field  "lora_path": "a3"    "model": "a3"   (the adapter IS a served model; other names 404)
 prefix cache       per adapter                          per adapter (block hash gets the adapter name as extra key)
```

- Where: flags `vllm/config/lora.py` (LoRAConfig, `MaxLoRARanks`; `max_cpu_loras < max_loras` raises), `vllm/engine/arg_utils.py`,
  `--lora-modules` parser `vllm/entrypoints/launchers/cli_args.py` (name=path or JSON), `vllm/entrypoints/openai/models/serving.py`
  (each static module is loaded at start via `engine_client.add_lora`: a bad path or a rank above `--max-lora-rank` stops the server at
  start; a request model that is neither the base name nor an adapter is "The model `x` does not exist" 404), scheduler
  `vllm/v1/core/sched/scheduler.py` (a request whose adapter would exceed `max_loras` waits, base requests never do),
  `vllm/lora/worker_manager.py` (LRU cache of `max_cpu_loras`), `vllm/v1/core/kv_cache_utils.py` (LoRA name in the block hash).
- FP8 weights + LoRA: expected to work. `BaseLinearLayerWithLoRA._apply_sync` calls the wrapped layer's own `quant_method.apply` (the
  block-FP8 / Triton kernel) on the bf16 activation and adds the bf16 adapter product with the punica kernels; the class sets
  `requires_unquantized_input = True`, so the pre-quantized-activation fusion is off for LoRA layers (`fusion/quant_activation.py`).
  The LoRA branch never touches the KV cache, so FP8 KV is independent. Upstream has no test for block-FP8 + LoRA (its quantized LoRA tests
  are AWQ / GPTQ), and an issue (#42488) reports FP8 W8A8 Llama + LoRA working on 0.20 while AWQ breaks. Open risks: issues #38606 (KV block
  corruption under rapid adapter alternation with prefix caching + chunked prefill, open) and #50602 (LoRA kernels not bit-stable), which
  would show as noisy answers, not as errors. If FP8 + LoRA fails to start or answer, the preflight falls back to bf16 weights at U = 200
  like #6a (bf16 KV needs `kv-cache-dtype: auto`: in vLLM the FP8 KV is a preset arg, a null cannot drop it).
- Code: `lora_settings(spec, root, kind)` in `scripts/plan_steps.py` (kind from `VALIDATE_ENGINE`, SGLang unchanged), experiment key
  `lora.style: model` → `cli/run.py _adapter_sender` → `measure/adapters/client.py with_adapter`; `lora-preflight` starts the exact capacity
  engine with 16 adapters, asks the base once and a0 … a3 by model name, and records `adapter_differs` (false = every adapter answered like
  the base: warning, the LoRA may be ignored). The dry-run fake engine returns 404 for model names not in `--lora-modules`.
- Run: `make session VENDOR=lightning PLAN=lora-vllm-preflight,lora-cap-vllm SESSION_NO=14a,14b` (~1.3 h ~ 1.0 credit, ONE vLLM start for the
  capacity plan): r16 × 16 adapters Zipf at U = 225 / 300 / 375 / 450, 10 min each; compare with vLLM without LoRA (standard 0.953 / 0.912 /
  0.825 at 225 / 300 / 450; U = 375 has no reference) and with SGLang's LoRA cost (−14 pt at U = 450, §2).

## 7. Results (sessions 13a-d, 14a-b, 1xL4, 1 seed)

One Lightning L4, FP8 weights + FP8 KV, chunk 256 (SGLang) / the equivalent vLLM preset with `--linear-backend triton`,
10-min levels, **1 seed each (rough)**. Light files: `results/runs/20261012-1058_session13a_lora-cap-a` ... `14b_lora-cap-vllm`.
Source of every number: `validate/levels/U=*.json`. No-LoRA baseline = same engine and U from session 8a (SGLang,
`20261011-1753_session8a_validate-u-chunk256`) or 8b (vLLM, `20261011-1753_session8b_*`); "-" = no matching baseline level
(8a has no U = 300; 8b has no U = 375 / 450). Delta = LoRA minus baseline, in points of attainment.

SGLang (attainment per tier; baseline 8a at U 150: 0.752 / 0.898 / 0.952, at U 225: 0.717 / 0.956 / 1.000):

```
 config                        U    strict  standard  relaxed | d std   d strict
 13a r16 x 16, Zipf           150   0.674   0.870     0.950   | -2.8    -7.8
                              225   0.665   0.925     1.000   | -3.1    -5.2
                              300   0.483   0.795     0.974   | -       -
 13b r64 x 16, Zipf           150   0.620   0.847     0.933   | -5.1    -13.2
                              225   0.584   0.882     0.997   | -7.4    -13.3
 13c r16 x 64, uniform        150   0.660   0.879     0.951   | -1.9    -9.2
                              225   0.597   0.876     0.984   | -8.0    -12.0
 13d as 13c, 16 slots         225   0.548   0.817     0.919   | -13.9   -16.9   (vs 13c: -5.9 standard)
```

vLLM 0.30.0 (14b, r16 x 16, Zipf; baseline 8b):

```
 U     strict  standard  relaxed | no-LoRA 8b (str / std / rel) | d std   d strict
 225   0.464   0.860     0.939   | 0.665 / 0.953 / 1.000        | -9.3    -20.1
 300   0.318   0.750     0.964   | 0.575 / 0.912 / 0.988        | -16.2   -25.7
 375   0.249   0.739     0.912   | -                            | -       -
 450   0.189   0.669     0.937   | -                            | -       -
```

Same U = 225, standard: SGLang no LoRA 0.956, LoRA r16 x 16 0.925; vLLM no LoRA 0.953, LoRA 0.860. No failed request
except one in 13c at U = 150. The run reports list only the three tiers, no per-class pattern, so no per-class tables.

**vLLM caveat, read first.** The preflight (14a, `lora-base.json`) says `adapter_differs: false`: base and adapters a0..a3
gave the identical answer ("Hi there!") to a trivial prompt. So that vLLM picks the adapter from the request `model`
field is **not proven**; the run only warned and went on. If vLLM ran the base model for every request, the 14b cost is
the overhead of the LoRA machinery, not proof that adapters were applied. Fix before quoting 14b: a prompt whose answer an
adapter must change, or a logprob compare.

Interpretation (SGLang, 1 seed, coarse levels):
- Realistic case, r16 x 16 Zipf (13a): about 3 points of standard at U 150-225 (0.870 vs 0.898, 0.925 vs 0.956), at the
  edge of one-seed noise (2-5 pt), so "small, ~3 pt". Strict loses 5-8 points, relaxed 0-0.2.
- High rank (13b r64) or many uniform adapters (13c, 64 adapters over 8 slots, churn): 7-8 points at U 225 (0.882, 0.876).
  At U 150 the gaps are 5.1 / 1.9: near or below noise.
- More slots (13d, `--max-loras-per-batch 16`) made it worse: 0.817 vs 0.876 at U 225, relaxed 0.919 vs 0.984. One seed, but
  larger than the noise; **not explained**. Not checked: whether a bigger slot pool / bigger LoRA batches slow the
  prefill-heavy step, or whether it is noise.
- vLLM: costs more, about 9 points at U 225 (0.860 vs 0.953), and degrades faster with U (-16 at U 300; standard 0.669 at
  U 450). Relaxed stays 0.91-0.96 up to U 450. Subject to the `adapter_differs` caveat.

What it means for capacity (inference, not measured): SGLang LoRA r16 x 16 Zipf has its standard edge about where no LoRA
has it, roughly U 225-260 (13a: 0.925 at 225, 0.795 at 300). Rank 64 or 64 uniform adapters put it a bit below 225 (0.88).
U = 150 is not informative: no LoRA is 0.898 there already (below 0.90). So the price of multi-LoRA vs one merged model per
department is about 3 points at the realistic setting.

Limits:
- **1 seed**: noise 2-5 points; gaps under ~3 points are noise (13a, 13c at U 150).
- 2-4 levels per config, no intermediate U: the edge is a bracket, not a number. No error bars.
- Baselines come from earlier sessions (8a / 8b), not re-measured with the LoRA runs.
- Random LoRA weights: this measures serving cost, not the quality of real adapters.
- 14a `adapter_differs: false`: vLLM adapter selection not proven (above).
- **Dropped** `lora-tune-overlap`: `--enable-lora-overlap-loading` needs `--max-loaded-loras <= 2 x slots`, incompatible with
  64 adapters (§5). The n = 16 uniform with / without overlap experiment was not run.
- Durations (steps.txt): 13a validate 2014 s, 13b 1335 s, 13c 1360 s, 13d 704 s, 14a preflight 244 s, 14b validate 2659 s.

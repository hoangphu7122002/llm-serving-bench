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

## 5. The same study on vLLM 0.30.0 (plans `lora-vllm-preflight` #14a, `lora-cap-vllm` #14b)

Read in the vLLM v0.30.0 source (GitHub tag, 2026-10-12); nothing here is measured yet.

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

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

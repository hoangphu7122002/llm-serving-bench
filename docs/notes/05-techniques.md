# 05 — The optimization techniques, one picture each

Legend: time runs left → right · `▓` = prefill · `■` = one decode step (one token).
Phases G1–G7 = [roadmap](../plan/roadmap.md) §5. (`g3-probe-backends.yaml` is named after GPU session #3, it runs in phase G2.)
Baseline diagnosis (note 04): **(a)** slow decode step, **(b)** prefill interrupts running decodes (dominant).

| # | Technique | Targets | Status | Plan |
|---|---|---|---|---|
| 1 | Continuous batching | throughput | on in baseline | — |
| 2 | CUDA graphs | CPU launch overhead | on in baseline | — |
| 3 | Prefix (radix) cache | prefill | on, no effect on 1-turn workload | G2, multi-turn workload |
| 4 | Chunked prefill | (b) | spike OK | G2 probe |
| 5 | Mixed chunk | (b) | — | G2 probe |
| 6 | Attention / sampling backend | (a) | spike OK | G2 probe |
| 7 | Speculative decoding | TPOT | NGRAM ⚠️, EAGLE3 pending | G2 probe (EAGLE3) |
| 8 | FP8 weights | (a), strict tier | spike OK | G2 |
| 9 | FP8 KV cache | memory | spike OK | G2 |
| 10 | Multi-LoRA | per-department models | spike OK (~9 %) | G4 |
| 11 | 2 GPUs: replica vs TP | capacity | — | G3 |
| 12 | Prefill–decode disaggregation | (b), fully | — | G3 feasibility, G4 full |

---

## 1. Continuous batching
```
 static:      A ■■■■■■ │wait for the whole batch│ C ■■■
              B ■■■    ░░░░░░ (idle slot)
 continuous:  A ■■■■■■
              B ■■■ ✓
              C     ▓■■■   ← joins as soon as a slot frees
```

## 2. CUDA graphs
```
 without:  CPU: launch k1 → launch k2 → launch k3 → …  (µs each, GPU waits)
 with:     CPU: "replay graph" → GPU runs k1 k2 k3 … back to back
```

## 3. Prefix (radix) cache
```
 req 1: [system | document X | question 1]  ▓▓▓▓▓▓▓▓▓▓  → KV stored in a radix tree
 req 2: [system | document X | question 2]  ░░░░░░░░▓▓  ← only the new suffix is prefilled
        └──── shared prefix → KV reused ───┘
```

## 4. Chunked prefill
```
 chunk 4096 (baseline; a 1000-token prompt goes in one piece):
   decode A ■■ ┊          ┊ ■■      ← A stalls ~200 ms → high ITL p99
   new P       ▓▓▓▓▓▓▓▓▓▓
 chunk 512:
   decode A ■■ ┊▓▓▓▓▓┊ ■ ┊▓▓▓▓▓┊ ■■   ← shorter, more frequent stalls
```

## 5. Mixed chunk
```
 off:  step 1 [prefill P]          step 2 [decode A, B]   ← one after the other
 on:   step 1 [prefill P + decode A, B]                   ← one GPU pass, weights read once
```

## 6. Attention / sampling backend
```
 same math, different kernels:
   Triton attention + PyTorch sampling     step ≈ 34 ms + ~1 ms per request (measured)
   FlashInfer attention + FI sampling      step ≈ ?  (probe)
 sampling picks 1 token out of 151k: a full-vocabulary sort per request is the suspect for (a)
```

## 7. Speculative decoding (EAGLE3 / NGRAM)
```
 normal:  target ■ → 1 token, ■ → 1 token, ■ → 1 token        (3 steps)
 spec:    draft guesses t1 t2 t3 t4  (small head / n-grams, cheap)
          target verifies in one step ■ → accepts t1 t2 t3, rejects t4
          → 3 tokens per target step
 at high load the batch is already full → verification cost eats the gain
```

## 8. FP8 weights
```
 each decode step reads every weight (bandwidth-bound, 300 GB/s on L4)
   bf16: 8 GB / 300 GB/s ≈ 27 ms   (measured 31 ms)
   fp8 : 4 GB / 300 GB/s ≈ 13 ms   (measured 21 ms) → the only way into the strict tier
```

## 9. FP8 KV cache
```
 24 GB: [ weights ][ graphs / activations ][ KV cache ............ ]
   bf16 KV: ~52k tokens
   fp8  KV: ~104k tokens → twice the requests or longer contexts
```

## 10. Multi-LoRA
```
              ┌─ adapter HR     (small, ~100 MB)
 base 4B ─────┼─ adapter Legal
 (one copy)   └─ adapter Sales  ← max-loras-per-batch = 2 → swapped in/out of GPU
 HR + Legal requests share a batch: base computed once, each adds its own LoRA delta (~9 %)
```

## 11. Two GPUs: replica vs tensor parallel
```
 replica:  LB ─┬─► GPU0 [full model]   → ~2× users, same per-request speed
               └─► GPU1 [full model]
 TP = 2:   req ──► GPU0 [½ model] ⇄ GPU1 [½ model]   → faster step, plus all-reduce over PCIe
                                                       (L4 has no NVLink)
```

## 12. Prefill–decode disaggregation
```
 req ──► GPU0 PREFILL ▓▓▓▓ ──KV via mooncake──► GPU1 DECODE ■■■■■■■
         (prefill only)                         (decode only, never interrupted)
 cost: one GPU does only prefill + KV transfer → G3 question: does PD beat 2 replicas?
```

---

## Combinations

```
 stack (additive):
   FlashInfer + chunk 512 + mixed chunk      → one probe variant
   FP8 weights + FP8 KV                      → spike OK
   probe winner + FP8                           → "best 1-GPU" config
   best 1-GPU × 2 replicas                   → the 2-GPU baseline
   prefix cache + session routing (gateway)  → higher hit rate

 trade-offs / to verify:
   speculative decoding at high load         → useful mainly for strict tier / few users
   speculative decoding + mixed chunk        → may be mutually exclusive in SGLang (check --help)
   LoRA + FP8 weights                        → support unknown, spike it
   PD vs 2 replicas                          → no interference vs one GPU spent on prefill
```

## Not in the 12 yet (backlog, try when there is time)

| Technique | What it does | Worth | When |
|---|---|---|---|
| `mem-fraction-static` | more VRAM for KV (GPU session #2 left only 3.95 GB ≈ 52k tokens) | ⭐⭐⭐ | **G2 probe** (`flashinfer-memfrac085`) |
| `max-running-requests` / `schedule-conservativeness` | cap the running batch / how eagerly prefills are admitted | ⭐⭐⭐ | **G2 probe** (`flashinfer-maxrun8`) |
| `enable-torch-compile` | fused kernels for small decode batches | ⭐⭐ | G2 |
| INT4 AWQ / GPTQ (w4a16) | 4-bit weights → ~2 GB read per step | ⭐⭐ | G2, with quality KL |
| W8A8 FP8 | FP8 tensor cores (Ada) speed up prefill; check whether our FP8 checkpoint already is | ⭐⭐ | G2 |
| Cache-aware router (`sgl-router`) | same prefix → same replica → higher cache hit | ⭐⭐ | G3–G4, 2 GPUs + multi-turn |
| HiCache (KV offload to CPU RAM) | evicted KV kept in RAM instead of recomputed | ⭐ | multi-turn, long sessions |
| `schedule-policy lpm` | serve longest cached prefix first | ⭐ | with prefix cache |
| Admission control / priorities | queue or reject above measured capacity | ⭐⭐ | gateway |
| Other engines (vLLM, TRT-LLM) | same workload, other engine | ⭐⭐ | roadmap |

Skipped: pipeline parallel (4B is too small), MTP (Qwen3-4B has no MTP head).

## MoE — can we host Qwen3-30B-A3B-Instruct-2507?

30.5B total params, 128 experts, 8 active per token → 3.3B active. 48 layers, 4 KV heads × 128.

```
 memory (24 GB per L4)                     weights          KV left      fits?
   1×L4  FP8   ~31 GB                       ██████████████▓  —            ✗
   1×L4  INT4 AWQ ~17 GB                    ████████░        ~3–4 GB      tight
   2×L4  FP8  TP=2 (~15.5 GB each)          ███████░░░ ×2    ~10 GB       ✓  ← main option
   2×L4  FP8  EP=2 (experts split)          same memory, different traffic          to try
 KV per token: 2·48·4·128·2 B ≈ 96 KB (bf16)  vs 144 KB for Qwen3-4B → more tokens per GB
```

```
 why MoE is fast at batch 1 but not at high load:
   each token touches 8 / 128 experts; a batch of B tokens touches 1 − (15/16)^B of them
     B =  1 →   6 %  → reads ~3.3 GB  per step  → very fast
     B =  8 →  40 %
     B = 16 →  64 %
     B = 32 →  87 %  → reads almost all 31 GB → step ≈ 15.5 GB / 300 GB/s ≈ 52 ms per GPU (TP=2)
   → great TPOT for few users, converges toward a dense 30B as users grow
```

- **Company question:** on 2×L4, two 4B replicas (more users) or one 30B-A3B (better answers)?
- **Needs:** `make predict` extended for MoE (expected experts touched per step instead of all params);
  a 2×L4 spike (2.37 credits/h): FP8 TP=2 starts? EP=2? INT4 on 1×L4?; quality comparison (GSM8K) vs 4B.
- **When:** spike in G3 (same 2×L4 session as replica / TP / PD); full comparison in G5.

## Order

```
 probe (7 variants) ──► winner ──► + FP8 ──► capacity search ──► quality KL
                                                    │
                          2 GPUs: replica vs TP vs PD ◄┘
                                                    │
                                          multi-LoRA ──► gateway
```

# 43 - Prefill roofline on paper, fit of the fixed and per-token cost, and the ceiling check (plan 0.4, 0.8, 0.12)

*2026-10-30 · CPU only, no new measurement. Code: `scripts/analysis/cost_fit.py` (test `tests/unit/scripts/test_cost_fit.py`) ·
numbers: `results/analysis/report/cost-fit.txt` · recompute everything below: `python scripts/analysis/cost_fit.py`.
Datasheet numbers are marked **[datasheet]**; they come from `config/hardware.yaml`, which records the NVIDIA L4 dense tensor-core peaks
(the datasheet headline numbers are twice as high because they assume sparsity). They were not re-fetched for this note.
Everything else is arithmetic on the Qwen3-4B config or a number from a stored run, with the source named.*

## 1. FLOP and bytes per token of Qwen3-4B (arithmetic)

Architecture (HF config of Qwen3-4B-Instruct-2507, local cache, not in git): 36 layers, hidden 2560, 32 heads x 128, 8 KV heads, MLP 9728, vocab 151 936, tied embeddings.

| Quantity | Value | How |
|---|---|---|
| parameters | 4 022 468 096 | `config/models.yaml` = body 3 633 315 840 + embedding 388 956 160 + norms |
| FLOP per token, 2 x params | **8.04 G** | the plan's "8 GFLOP/token" |
| FLOP per token, body only | 7.27 G | the lm_head matmul is needed only for the last prompt token in prefill |
| attention, mean prompt 2004 tokens | +0.59 G (+8 %) | 4 x 4096 x 36 layers x (2004 / 2) |
| KV per token | 73 728 B FP8, 147 456 B bf16 | 2 x 36 x 8 x 128 x bytes (`config/kv_reuse.yaml`) |

Recompute: `python scripts/analysis/cost_fit.py | sed -n '/## 3/,/## 4/p'`

## 2. Prefill: achieved against the roof

**[datasheet]** L4: 242 TFLOPS FP8, 121 TFLOPS BF16 (dense), 300 GB/s. Ridge point (peak FLOP / peak bytes): FP8 807 FLOP/byte, BF16 403 FLOP/byte.

| Prefill speed | ms/token | tok/s | TFLOPS (8.04 G/token) | share of FP8 peak | share of BF16 peak | Source |
|---|---|---|---|---|---|---|
| **[datasheet]** compute floor, FP8 | 0.0332 | 30 081 | 242 | 100 % | - | arithmetic |
| **[datasheet]** compute floor, bf16 | 0.0665 | 15 041 | 121 | - | 100 % | arithmetic |
| achieved, FP8, SGLang chunk 256 | 0.197 | 5 076 | 41 | **17 %** | 34 % | note 12 section 2, run 8a, 167 requests on an empty L4 |
| plan "about 5k tok/s" | 0.2 | 5 000 | 40 | 17 % | 33 % | plan section 0, Step 59 |
| fit, bf16, SGLang default chunk, mixed prompts | 0.127 | 7 878 | 63 | 26 % | 52 % | section 4 below, `capacity-baseline` of run 3 (538 requests, U <= 4) |
| fit, bf16, flashinfer + mixed chunk | 0.115 | 8 713 | 70 | 29 % | 58 % | same, `capacity-best` (554 requests) |

Two readings that follow from the arithmetic, not from a profiler:

- The 5k tok/s in the plan is **17 % of the FP8 peak**. The same hardware reaches 52-58 % of its BF16 peak with big default chunks (4096 tokens) on bf16. So the gap to the datasheet is not "the GPU cannot do more"; part of it is the 256-token chunk.
  > **Correction (2026-11-01, Step 197):** the fit rows pool first and later turns of run 3; later turns stay at about 122 ms whatever their length (radix cache, our reading). First turns alone give b = 0.231 (Triton) and 0.206 ms/token (FlashInfer) = 29 % and 32 % of the bf16 peak, prefill ceilings 768 and 859 users (`report/figures/data/ch04-fit-params.csv`, report Ch4 Table tab:ch04-fit). The 52-58 % share and "part of the gap is the 256-token chunk" are not supported. The 0.197 of run 8a was not checked for the same mix (no per-request file in git).
  > **Update (2026-11-01, Step 198):** checked on the HF request files: first turns of run 8a give 0.216 ms/token (124 requests), ceiling 817 users; the 0.197 is kept (`results/analysis/predict/calibration-first-turn.txt`).
- A 256-token chunk is below the FP8 ridge: its matmuls do 2 x 256 = 512 FLOP per weight byte against a ridge of 807. Per chunk the compute takes 8.5 ms but reading the 4.02 GB of FP8 weights takes 13.4 ms **[datasheet bandwidth]**, so the floor of a 256-chunk is 0.052 ms/token (19 000 tok/s), not 0.033. The measured 0.197 is then 27 % of the chunk floor. Bigger chunks are more efficient (note 12 section 4: SGLang default chunking 0.041 vs 0.063 ms/token on L40S); the price is that every chunk stretches the decode steps of running requests (note 12 section 3).
- Not isolated here: how much of the missing 3.7x is kernel efficiency, launch gaps or the power cap (plan 0.5 sampler logs SM clocks for the first time). The roofline says where the roof is, not why we are under it.

Caveat on the fit rows: they are bf16 on SGLang with the default chunk (4096), from the only per-request files in git; they are not FP8, not chunk 256, not vLLM. They bound what the same L4 does with large chunks; they do not replace the 0.197.

## 3. Decode: bytes per step

Batch 1, mean context 2052 tokens (2004 prompt + half of 96 answer tokens), KV read once per step:

| Weights | Bytes per step | **[datasheet]** floor at 300 GB/s | Measured idle TPOT | Achieved bandwidth | Source of TPOT |
|---|---|---|---|---|---|
| FP8 | 4.17 GB (4.02 + 0.15 KV) | 13.9 ms (72 tok/s) | 21.6 ms | 193 GB/s = **64 %** | note 12 section 2, run 8a |
| bf16 | 8.35 GB (8.04 + 0.30 KV) | 27.8 ms (36 tok/s) | 33.9 ms | 246 GB/s = **82 %** | note 12 section 2; the fit of section 4 gives 34 ms too |

Decode is close to its roof in bf16 and 64 % of it in FP8 (plan section 0 quotes 58-62 % from note 21, single stream 43-46 tok/s vs ~75; same order). At batch 1 the weights are read for one token, so the step is bandwidth-bound; with more sequences the same weight read is shared, which fits TPOT growing by only 3.2 ms per extra sequence in section 4 (not tested separately).

## 4. Fixed and per-unit cost: TTFT = a + b x prompt tokens, TPOT = c + d x sequences (plan 0.8)

From the per-request files in git: light levels (U <= 4) for TTFT, U <= 16 for TPOT with the concurrency counted per request from overlapping streams. 95 % intervals = bootstrap over requests (seed 0; requests of one user are correlated, so intervals are a little too narrow).

| Group (run, config) | n | a ms [95 %] | b ms/token [95 %] | tok/s = 1/b | c ms [95 %] | d ms per sequence [95 %] |
|---|---|---|---|---|---|---|
| run 3 `capacity-baseline`: SGLang bf16, default | 538 | 61 [17, 109] | 0.127 [0.099, 0.154] | 7 878 | 34.1 [31.9, 36.3] | 3.24 [2.97, 3.52] |
| run 3 `capacity-best`: SGLang bf16, flashinfer, mixed chunk | 554 | 73 [33, 112] | 0.115 [0.090, 0.139] | 8 713 | 33.5 [31.8, 35.2] | 3.26 [3.02, 3.48] |
| g2 baseline: SGLang bf16, 1000 x 250 synthetic | 8 | mean TTFT 176 ms at 1000 tokens (constant prompt: a and b not separable) | - | - | 34.4 [33.7, 35.3] | 1.16 [1.06, 1.26] |

- The two configs are **not distinguishable** by (a, b): the intervals overlap almost entirely, so the +0.01 ms/token between them is noise at this sample size.
- Fixed cost a is 60-75 ms (not broken down into tokenizer, scheduling and first step); per-token cost is about 0.12 ms. Single stream TPOT c = 34 ms matches the bf16 batch-1 TPOT of note 12 (33.9 ms).
- d is larger on the mixed workload (3.2 ms) than on the constant 1000 x 250 one (1.2 ms): on the mix the other sequences include long prompts whose prefill chunks stretch the decode step (note 12 section 3).
- **Not computable here:** no per-request file of vLLM, of FP8, of chunk 256 or of any level above U 16 is committed (they are on the Hub). Fits for vLLM and for FP8 need `requests.parquet` pulled from the Hub; the script reads any `<group>/levels/U=*.parquet` under `--runs`, so a pull into a folder is enough. The 0.6B groups of g1 have no light level (lowest U 16) and constant prompts, so they show only TPOT in `cost-fit.txt`.

## 5. Ceiling arithmetic: does prefill capacity explain the edge of 225 users? (plan 0.12)

Users = (prefill tok/s / mean prompt tokens) x (think + turn time). Workload as sent (note 12 header): mean prompt 2004 tokens, mean answer 96, think 351.5 s. Turn time = a + b x 2004 + 95 x TPOT.

| Prefill speed used | tok/s | Turn s | Requests/s the GPU can prefill | Users ceiling | Prefill busy at 225 users | Ceiling / edge |
|---|---|---|---|---|---|---|
| FP8 chunk 256, 0.197 ms/token (note 12) | 5 076 | 2.45 | 2.53 | **897** | 25 % | 4.0x |
| plan 5k tok/s | 5 000 | 2.45 | 2.50 | 883 | 25 % | 3.9x |
| fit bf16 default chunk (0.127) | 7 878 | 3.86 | 3.93 | 1 397 | 16 % | 6.2x |
| fit bf16 flashinfer + mixed (0.115) | 8 713 | 3.79 | 4.35 | 1 545 | 15 % | 6.9x |

Other estimates of the same row from note 12 section 3: paper model (datasheet + Little) 5 301; with measured prefill efficiency and +7.8 ms per step 3 918; prefill-alone 897 (the first row here, reproduced); simulator with head-of-line and chunks 159; measured 260 (SGLang) / 320 (vLLM). The edge of this plan is 225 (3 seeds, Step 98).

**Verdict, stated plainly: the arithmetic does not support a "prefill throughput is saturated" reading of the edge.** At 225 users the prefill engine would be busy about 25 % of the time (15-25 % over the rows), and the prefill ceiling sits 4-7x above the measured edge. If prefill capacity alone set the edge, the two would match; they differ by a factor of four.

What it does support, together with note 12 section 3 and plan section 0: prefill is still the cause, but through waiting, not through capacity. A single 4-8k prompt takes 1-1.6 s of prefill on the L4 and everything behind it waits; the simulator that includes this head-of-line effect and chunk interleaving lands at 159 (below the measured 260-320, so it over-explains), while capacity alone gives 897 (above). The measured edge lies between: consistent with "the loss is waiting behind long prefills", which is what plan 0.1 (wait table by bucket) is meant to check directly. This arithmetic cannot separate that from other limits (power cap, CPU, client cap; plan 0.5, 0.10).

Limits: one workload mean (2004 tokens; a mean hides that ~29 % of prompts are >= 3000 tokens), the fit rows are bf16 and not the FP8 final config, the edge of 225 is borderline (mean - sd 0.889) and the 0.197 comes from 167 requests of one run.

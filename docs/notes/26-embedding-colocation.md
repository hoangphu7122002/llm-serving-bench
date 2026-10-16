# 26 — Embedding sidecar on the LLM's L4 (plan, nothing run, 2026-10-15)

Owner question: can a small embedding model share ONE L4 with the LLM without hurting it? Note 25 assumed it
("embedding co-located"); this measures it. A third model, a rarely used VLM, is the last section (25c / 25d).

- LLM: Qwen3-4B-Instruct-2507 FP8 + FP8 KV, SGLang, flashinfer, mixed chunk, chunked-prefill-size 256 (the 24a config).
- Sidecar: Qwen3-Embedding-0.6B (`config/models.yaml` key `qwen3-embedding-0.6b`, bf16, ~1.2 GB), a SECOND SGLang
  process on the same GPU with `--is-embedding`, endpoint `/v1/embeddings`.
- Load: the usual closed-loop validate load on the LLM (real think time, 600 s window) + an open-loop Poisson load on
  the sidecar during every level: `rate_per_s` calls, each `input_tokens` = 512 tokens of corpus text (rag documents).

## Success criteria (owner)
1. LLM standard attainment drops <= 0.02 vs the same level without the sidecar. Baseline, NOT re-measured: 24a,
   U=225, 3 seeds: **0.906 ± 0.017** → the bar is a mean >= 0.886.
2. Embedding p95 latency <= 100 ms per call (<= 512 input tokens), in every repeat.

## Plans (both DRAFT, NOT RUN; one engine start each)
| plan | session | rate | U | seeds | cap | cost (estimate) |
|---|---|---|---|---|---|---|
| `one-l4-embed-sidecar` | 25a | 0.2 calls/s (realistic) | 225 | 1, 2, 3 | 1.0 h | ~$0.9 |
| `one-l4-embed-sidecar-stress` | 25b | 20 calls/s (100x) | 225 | 1 | 0.6 h | ~$0.45 |

Realistic rate: U=225 sends ~0.57 LLM requests/s, ~30% are rag → one embedding per rag request ≈ 0.2 calls/s.
Before either run (CPU, ~1 min): `modal run scripts/vendors/modal/app.py::setup --models qwen3-embedding-0.6b`.

## How it works
- Plan param `VALIDATE_SIDECAR` (one object or a list): `{"kind": "embedding", "model": "qwen3-embedding-0.6b",
  "mem_fraction": 0.12, "rate_per_s": 0.2, "input_tokens": 512}` (+ optional `port`, `engine_args`, `limit_p95_ms`).
  Checked on the laptop by `scripts/plan_steps.py sidecar_settings`.
- `cli.run` starts each sidecar (`sglang-default` + `--is-embedding --disable-radix-cache --context-length 2048
  --mem-fraction-static <mem_fraction>`) **before** the LLM engine, waits until healthy, stops it after the LLM.
  Log: `validate/sidecar<i>.server.log`.
- Per level: `validate/levels/sidecar/<stem>.embed.json` (sidecar i > 0: `<stem>.embed<i>.json`): n, n_failed,
  p50 / p95 / p99 ms of the calls sent in the LLM's measurement window, verdict (pass = p95 <= 100 ms and <= 1% failed;
  no-data = no served call). Own folder so the level globs never pick them up.
- The report adds a "Sidecar on the same GPU" table: per level, LLM standard attainment next to the embedding p95.
- Without `VALIDATE_SIDECAR` nothing changes (every earlier plan). Dry run: the fake engine answers `/v1/embeddings`.

## Memory split (L4 ~22.5 GiB usable)
SGLang's `mem-fraction-static` = the share of TOTAL GPU memory for weights + KV pool: after its static allocation a
process leaves (1 − fraction) × total free, counted from the memory free when IT starts. Hence the order: sidecar first.
- Sidecar 0.12: leaves ~19.8 GiB free; ~1.2 GB weights + ~1 GB KV pool (~9k bf16 tokens) + ~1 GB context / runtime.
- LLM 0.75 (started second): KV ≈ 0.75 × 22.5 − ~2.5 (sidecar) − ~4.5 (weights) − ~0.5 (context) ≈ 9 GB (~120k FP8
  tokens); 0.25 × 22.5 ≈ 5.6 GiB stay free for both processes' activations and CUDA graphs.
- The plan step refuses a sidecar without the LLM's own `mem-fraction-static` in `VALIDATE_ENGINE_ARGS`, and a sum of
  fractions > 0.90.
- Started the other way round (LLM first at 0.75), the sidecar would find ~5 GB free and fail at start.

## How to read the result
- Both criteria pass at 0.2/s → co-location is safe at the realistic rate; 25b says how much headroom there is.
- LLM drops > 0.02: two causes are mixed. (a) the smaller KV pool (24a ran with SGLang's default fraction, larger
  pool; check `max_total_num_tokens` in both server.logs), (b) shared SMs (embedding prefill steals compute; shows
  first in TTFT, the strict / standard TTFT bound). If 25b drops much more than 25a, it is (b).
- Embedding p95 > 100 ms at 0.2/s: the sidecar waits behind the LLM's kernels; at 20/s it may also queue on its own
  small pool (sidecar0.server.log: `#queue-req`).

## Assumptions to verify in a 3-minute smoke start on the GPU (not verifiable offline)
- SGLang 0.5.20 serves Qwen3-Embedding-0.6B with `--is-embedding` on `/v1/embeddings` and accepts `{"model": "default",
  "input": "<text>"}`; the record step checks the flags exist (`is-embedding`, `disable-radix-cache`, `context-length`).
- The memory formula above (SGLang `profile_max_num_token`: free after weights − total × (1 − fraction)); two SGLang
  processes coexist on one GPU at 0.12 + 0.75 without OOM.

## Rates in context
Our trace mix is chat 76.6 / rag 13.4 / code 10 %. At U=225 (~0.57 LLM requests/s) one embedding per rag request is
~0.08 calls/s, so 25a's 0.2 calls/s is already ~2.6x the realistic rate (25b's 20/s is ~250x).

## Sharing the SMs
All processes share the GPU by **time-slicing**: no MPS, no SM cap (each process gets the whole GPU in turns; kernels
of different processes do not run side by side). Memory is split, compute is not. If 25b or 25d show harm to the LLM,
the follow-up is MPS (`CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` per process) — not planned yet.

## Third model: a VLM sidecar (plans 25c / 25d, DRAFT, NOT RUN, 2026-10-15)
Owner question: after 25a (LLM + embedding: standard **0.904 ± 0.019** vs 0.906 ± 0.017 alone; embedding p95 54-63 ms),
can a rarely used vision-language model join on the SAME L4?

- Model: Qwen3-VL-4B-Instruct, official FP8 checkpoint `Qwen/Qwen3-VL-4B-Instruct-FP8` (key `qwen3-vl-4b-fp8`):
  3.63 B FP8 + 1.19 B bf16 parameters (vision tower, embeddings, lm_head stay bf16) ≈ 6.0 GB of weights.
  Before either run: `modal run scripts/vendors/modal/app.py::setup --models qwen3-vl-4b-fp8` (~6 GB, CPU only).
- Engine: SGLang 0.5.20 (`Qwen3VLForConditionalGeneration` is in the wheel; multimodal turns on by itself; the
  checkpoint's chat template, no `--chat-template`) + `--disable-radix-cache --context-length 8192
  --mm-attention-backend triton_attn --max-running-requests 16` (`plan_steps.py` SIDECAR_VLM_FLAGS; triton_attn is
  0.5.20's own vision-attention pick off Hopper, set so the record step checks it).
- Load (`measure/adapters/sidecar.py` VlmLoad, `measure/domain/vlm.py`): open-loop Poisson, each request ONE
  synthetic 1024 x 1024 PNG (a seeded mosaic of 32-px tiles built with stdlib zlib: different pixels every request, so
  no multimodal cache hit; 1024 image tokens = 32 px per token) as a base64 data URL in `image_url` content + a
  200-token chat text, 300 streamed answer tokens (ignore_eos), timed by the LLM's own `stream_chat`.
- Per level: `validate/levels/sidecar/<stem>.vlm.json`: n, n_failed, TTFT / TPOT p50 / p95, attainment (share of all
  requests with TTFT <= 2 s and TPOT <= 50 ms; failed = missed), verdict pass at >= 0.90. The report's sidecar table
  gets three VLM columns next to the embedding row.

| plan | session | VLM rate | embedding | U | seeds | cap | cost (estimate) |
|---|---|---|---|---|---|---|---|
| `one-l4-embed-vlm-sidecar` | 25c | 0.05 req/s (rare use) | 0.2 calls/s | 225 | 1, 2, 3 | 1.2 h | ~$1.1-1.3 |
| `one-l4-embed-vlm-sidecar-stress` | 25d | 0.5 req/s (10x) | 0.2 calls/s | 225 | 1 | 0.7 h | ~$0.55 |

0.05 requests/s is an **ASSUMPTION**: no published share of image-bearing requests was found for an internal
assistant. ~30 VLM requests per 600 s window in 25c (one miss = 0.033 of the share); ~300 in 25d.

Criteria (owner): LLM standard mean >= **0.884** (25a 0.904 − 0.02, read against 25a's sd 0.019); embedding p95
<= 100 ms; VLM attainment >= 0.90 — in every repeat.

### Memory split, three processes (L4 ~22.5 GiB usable)
SGLang 0.5.20 (`kv_cache_configurator._profile_available_bytes`): KV budget = free now − (1 − fraction) × free **at
this process's start**. So the fractions multiply: free at the end = total × Π(1 − fraction). 25a fits it: LLM pool
= 0.75 × ~19.4 − 4.5 GB ≈ 10 GB = 137k FP8 tokens (the log). The formula in "Memory split" above (fractions of the
TOTAL, summed <= 0.90) was an approximation; with three processes the sum rule cannot hold (the VLM alone needs
~0.4 of what is free), so `plan_steps` now checks **Π(1 − fraction) >= 0.12** (25a: 0.22, 25c: 0.132).
- Embedding 0.12 first: ~2.7 GiB, leaves ~19.8 (~19.4 after its CUDA context).
- VLM 0.40 second: 0.40 × 19.4 ≈ 7.8 GiB = ~6.0 GB weights + 0.1 GB mm cache + ~1.7 GB bf16 KV (~11k tokens ≈ 8
  requests of ~1.5k); leaves ~11.6 (~11.0 after its context and CUDA graphs).
- LLM 0.75 last: 0.75 × 11.0 ≈ 8.3 GiB = ~4.5 GB weights + ~3.7 GB FP8 KV ≈ **50k tokens** (72 KiB/token; 137k in 25a).
  [WRONG, corrected below: 25a used ~11-15% of its pool at U=225 = ~15-28k tokens] the pool may shrink to ~20k tokens (10x that peak + one long
  request) before it can bind, so 50k is safe — but check `max_total_num_tokens` in server.log.
- Free at the end ≈ 22.5 × 0.88 × 0.60 × 0.25 ≈ 3.0 GiB for all three processes' activations (ViT on ~4k patches,
  the VLM's ~1.2k-token prefill, the LLM's chunk-256 prefill, CUDA graphs).

### How to read 25c / 25d
- All three criteria pass in 25c → a rare VLM fits next to the LLM and the embedding model on one L4.
- LLM drops > 0.02: (a) the smaller KV pool (50k vs 137k; check `#token` usage in server.log), (b) the VLM's image
  prefill + ViT taking SM time (time-slicing) → shows first in LLM TTFT (strict / standard TTFT bound). If 25d drops
  much more than 25c, it is (b); then MPS is the follow-up.
- VLM misses its SLO at 0.05/s: its own TTFT (ViT + 1k-token prefill queued behind LLM kernels); at 0.5/s also its small
  KV pool (`#queue-req` in sidecar1.server.log).

### Assumptions to verify in a 3-minute smoke start (read from the wheel offline, nothing run)
- SGLang 0.5.20 serves Qwen3-VL-4B-Instruct-FP8 with the flags above on `/v1/chat/completions` with a data-URL
  `image_url`, no `--chat-template` needed; FP8 ViT layers stay bf16 (checkpoint `ignored_layers`).
- A 1024 x 1024 image → 1024 image tokens (HF `preprocessor_config.json`: patch 16, merge 2; SGLang's own resize
  factor 28 is a Qwen2-VL constant — if it applies, ~1369 tokens, same order).
- The memory split above: three SGLang processes at 0.12 / 0.40 / 0.75 start without OOM; the VLM's weights fit in
  0.40 of what is free (`Loaded weights leave no GPU memory for the KV cache` in sidecar1.server.log otherwise).

## Results (2026-10-15): embedding sidecar on the LLM's L4, U=225 (25a realistic, 25b stress)
Setup as the plans: LLM Qwen3-4B FP8 (mem fraction 0.75) + Qwen3-Embedding-0.6B sidecar (0.12, started first), SGLang 0.5.20, no MPS (time-slicing). Baseline 24a (no sidecar): standard 0.906 ± 0.017. Runs `results/runs/20261015-0910_session25a_*`, `20261015-1738_session25b_*`.

| | embedding rate | LLM standard | LLM strict | embedding p50 / p95 / p99 | verdict |
|---|---|---|---|---|---|
| 24a no sidecar | 0 | 0.906 ± 0.017 | 0.647 | - | - |
| **25a** (3 seeds) | 0.2 calls/s (334 calls, 0 failed) | **0.904 ± 0.020** | 0.631 | 48 / 54-63 / 59-221 ms | **pass** (LLM drop 0.002 <= 0.02; p95 <= 100 ms) |
| **25b** (1 seed) | 20 calls/s (12193 calls, 0 failed) | **0.462** | 0.086 | 81 / 319 / 5876 ms | **fail** (LLM drop 0.44; p95 3x the limit) |

- **Realistic load is fine.** The trace mix (rag 13.4% of requests) gives ~0.08 calls/s at U=225; 25a used 0.2 (2.6x that) and the LLM did not move (paired per seed: -0.007, -0.006, +0.006). The 137k-token KV pool was never the limit (peak use ~1.4k tokens).
- **100x the realistic rate breaks it.** At 20 calls/s (~10k tokens/s of extra prefill) the LLM falls from 0.906 to 0.462 and the embedding misses its own p95. Time-slicing gives the LLM no protection. The break point is between 0.2 and 20 calls/s (not pinned: one more level, e.g. 2 calls/s, would; ~$0.45).
- Consequence for the design (note 25): co-locate embedding on the LLM GPU for query embedding (one call per rag request); bulk indexing must run elsewhere or off peak. If a burst of embedding is expected, MPS with an SM cap is the next thing to test.
- Cost (backup, estimate): 25a ~$0.9, 25b ~$0.45.

## First 25c attempts (2026-10-15): cancelled, then OOM at the LLM start; LLM share 0.75 -> 0.60
- Attempt 1 (18:34 local): cancelled ("Received a cancellation signal", "Runner terminated") ~3 min into validate, before the LLM started. Same pattern as 24a (cancel 2 min after a laptop clamshell sleep, 00:23). Most likely the laptop slept and the `modal run` client disconnected; not confirmed by Modal. Both sidecars had started (embedding 13k-token pool, VLM 10k-token pool, /health 200). ~$0.15.
- Attempt 2 (21:06 local, `caffeinate`): the LLM (started last at 0.75) died in CUDA-graph capture: `CUDA out of memory, tried to allocate 512 MiB`, 0.5 GiB free. Log: embedding 0.12 -> 18.6 GiB free, VLM 0.40 (weights 5.84 GB, pool 10k tokens) -> 11.0 free; the LLM saw 10.5 GiB at start, weights 4.3 GB, pool 3.56 GB (52k tokens), then only 0.52 GiB free: too little for the graph and activations of mixed chunk + flashinfer. The "keeps (1 - fraction) x free at its start" rule held for the pool (0.25 x 10.5 = 2.6 GiB reserve) but the real overhead after the pool was ~2.1 GiB, not ~0.
- Fix: LLM share 0.60 (reserve 0.40 x 10.5 = 4.2 GiB, +1.6 GiB; pool ~2 GB = ~29k FP8 tokens, NOT enough: the real peak in 24a / 25a is 15-28k tokens, see the 25c result). The product of (1 - fraction) is 0.211 (>= 0.12). Embedding and VLM unchanged. ~$0.15 lost.

## Results (2026-10-16): embedding rate ladder, a VLM on the LLM's GPU (25c), and a VLM on text-only requests (26a)
All 1 x L4, SGLang best config, U=225. Baseline 24a (no sidecar): standard 0.906 ± 0.017 (seed 1: 0.889).

**Embedding rate ladder (seed 1, standard of the LLM; embedding p95 must be <= 100 ms)**

| embedding calls/s | LLM standard | vs 24a seed 1 | embedding p50 / p95 / p99 |
|---|---|---|---|
| 0 (24a) | 0.889 | - | - |
| 0.2 (25a) | 0.882 | -0.007 | 48 / 54-63 / 59-221 ms |
| 1 (25g) | 0.870 | -0.019 | 47 / 73 / 338 ms |
| 2 (25e) | 0.858 | -0.031 | 47 / 81 / 604 ms |
| 20 (25b) | 0.462 | -0.43 | 81 / 319 / 5876 ms |
- The trace mix gives ~0.08 calls/s at U=225. The LLM loses ~0.02 at ~1 call/s (12x that) and collapses at 20/s. One seed per point (noise +-0.03): read the trend, not each point. Embedding p95 stays under 100 ms up to 2 calls/s.

**25c: LLM + embedding (0.2/s) + VLM (0.05 req/s) on one GPU, 3 seeds (LLM mem fraction 0.60)**

| | LLM standard | LLM strict | embedding p95 | VLM (TTFT <= 2 s, TPOT <= 50 ms) |
|---|---|---|---|---|
| 25a (no VLM) | 0.904 ± 0.020 | 0.631 | 54-63 ms | - |
| 25c | **0.508 ± 0.028** | 0.246 | 69-76 ms (pass) | **fails**: TTFT p95 710-735 ms, TPOT p95 58-61 ms, attainment 0.25 / 0.32 / 0.18 |
- The LLM's KV pool was only **28.8k tokens**; its log shows **98% used and a queue up to 11 requests**: the pool bound. The earlier claim that 25a peaked at ~1.4k tokens was wrong (the real peak in 24a / 25a / 25e / 25g is 11-15% of a 137-200k pool = 15-28k tokens). So the collapse mixes two causes: the shrunk KV pool and the VLM taking GPU time (about one VLM request decoding at any time at 0.05 req/s x ~15 s). 25c cannot separate them.
- Decision (owner): the VLM leaves the LLM's GPU. The LLM keeps the embedding sidecar on every replica; the VLM becomes its own on-demand (cold-start) pool. A rerun of 25c at LLM fraction 0.70 was dropped.

**26a: Qwen3-VL-4B-FP8 serving text-only requests (3 seeds, same config and load as 24a)**

| model | standard | strict | relaxed |
|---|---|---|---|
| Qwen3-4B-Instruct-2507 (24a) | 0.906 ± 0.017 | 0.647 | 0.986 |
| Qwen3-VL-4B-FP8 (26a) | **0.664 ± 0.069** (0.605 / 0.647 / 0.740) | 0.370 | 0.916 |
- A VLM does not replace the text LLM here. Why (per-request logs of both runs; the prompts and outputs are identical: same input tokens, output p50 23 tokens):

| | Qwen3-4B (24a) | Qwen3-VL-4B (26a) |
|---|---|---|
| decode, ms per token at 1 / 2 / 4 running | 22.2 / 23.9 / 34.1 | **22.1 / 22.9 / 31.8** (same) |
| prefill throughput (batches >= 250 new tokens, median) | 5006 tok/s | **3263 tok/s (-35%)** |
| TTFT p50 / p90 | 396 / 1411 ms | **825 / 2607 ms** (2.1x) |
| TPOT p50 / p90 | 22.9 / 37.5 ms | 25.6 / **68.7 ms** |
| KV pool, peak use | 137k, 14% | 165k, 14% (not the limit) |
- Cause (SGLang log): "Breakable CUDA graph is incompatible with multimodal model; disabling prefill CUDA graph". SGLang switches the prefill CUDA graph off for any multimodal model, even for text-only requests. With chunked prefill 256 every chunk is a small batch, so the launch overhead is paid in full: prefill is 35% slower, queues build (TTFT 2x), and with mixed chunk the decode steps that share a batch with a prefill chunk slow down (TPOT p90 +83%). Decode alone is unchanged, so the weights (6.0 GB vs 4.5 GB) are not the cause.
- Not tried (possible fixes): a larger prefill chunk (fewer, bigger batches, but worse TPOT), or loading the VL checkpoint's language model as a plain Qwen3 text model (graph back on; the weights are still a different model). Text quality of the VL model is not measured (public benchmarks only, note 27).
- Cost (estimate): 25c ~$0.9, 25e ~$0.3, 25g ~$0.35, 26a ~$0.6.

## Fixes tried for the Qwen3-VL text path (2026-10-16): 26b and 26c
- **26b (SGLang, `--cuda-graph-backend-prefill tc_piecewise`):** the server asserts at start: "Mixed chunk prefill requires the breakable prefill CUDA graph backend; got 'tc_piecewise'". Our best config has mixed chunk on, and the breakable backend is what multimodal models disable: the two cannot be combined. A retry would need mixed chunk off (a different config than the best one). ~$0.1.
- **26c (vLLM 0.30.0, text-only mode `limit-mm-per-prompt.image 0` and `.video 0`, budget 256, linear triton; U=225, seed 1):** standard **0.888**, strict 0.641, relaxed 0.974; the log says "All limits of multimodal modalities supported by the model are set to 0, running in text-only mode". Same seed on SGLang: 0.605 for Qwen3-VL, 0.889 for Qwen3-4B. So the penalty belongs to SGLang's multimodal path, not to the model. One seed (noise +-0.03), text-only mode (images off). ~$0.5.

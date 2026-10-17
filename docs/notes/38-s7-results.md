# 38 — S7 results: the real engine behind a Modal web endpoint (plan: note 37) (2026-10-17)

SGLang (FP8 weights + FP8 KV, chunk 256, mixed chunk, flashinfer) on 1 x L4, closed loop with zero think time, 45-60 s per level, one run each. **Direct** = client inside the GPU container (localhost); **via Modal** = client in a CPU container in us-east calling the public `web_server` URL. Raw data: `results/spike/20261017-064944_s7-remote.json` (run A, backup account, GPU in us-east: via Modal only, plus the direct level 8 printed in the driver log) and `20261017-065853_s7.json` (run B, main account, 45 s levels, direct and via Modal, **GPU in eu-south**).

## 1. Results (run B, both paths measured; TTFT in seconds)
| Mix | Streams | TTFT p50 direct -> Modal | TTFT p95 direct -> Modal | TPOT p95 direct -> Modal | Failed (direct / Modal) |
|---|---|---|---|---|---|
| 500 in / 150 out | 8 | 0.12 -> 0.42 | 0.47 -> 0.73 | 25.3 -> 26.1 ms | 0 / 0 |
| 500 / 150 | 24 | 0.15 -> 0.58 | 0.63 -> 1.42 | 32.7 -> 33.2 ms | 0 / 0 |
| 500 / 150 | 48 | 0.33 -> 0.81 | 1.95 -> 2.60 | 46.5 -> 45.1 ms | 0 / 1 |
| 3000 / 150 | 4 | 0.48 -> 0.74 | 1.07 -> 1.45 | 30.1 -> 30.3 ms | 0 / 0 |
| 3000 / 150 | 12 | 1.06 -> 1.26 | 3.51 -> 3.76 | 52.2 -> 52.0 ms | 0 / 0 |
Run A (GPU in us-east, same region as the client), via Modal only, 500 / 150: 8 streams TTFT p50 0.25 / p95 0.41, 24: 0.39 / 0.65, 48: 1.07 / 1.89; direct at 8 streams in the same run: p50 0.12 / p95 0.32. Engine ready ~113-160 s after the deploy (warm caches), not the ~4 min of a full cold start.

## 2. What it says
1. **TPOT: no overhead.** Direct and via Modal are the same within noise (25-52 ms at every level). Streaming through the entry path costs nothing per token.
2. **TTFT: Modal adds about +0.13 s at p50 when the GPU and the caller share a region** (run A, 8 streams: 0.12 -> 0.25) **and +0.2 to +0.5 s when they do not** (run B: GPU in eu-south, client in us-east). The p95 overhead is +0.1 to +0.8 s and noisy (one run per cell, 40-500 requests). This matches the entry overhead of 0.16-0.5 s measured with the fake engine (note 36).
3. **The GPU region is not pinned by default**: run A landed in us-east, run B in eu-south. A region move changes TTFT by a few hundred ms, which is 20-50% of the 1 s standard-tier budget. Pools must be pinned to a region next to the gateway (`region=` on the GPU function; Modal may charge a price multiplier for a pinned region: check before use).
4. The engine itself bends between 24 and 48 streams of 500 / 150 tokens (direct TTFT p95 0.63 -> 1.95 s) and at 12 streams of 3000 tokens (3.5 s). Those are closed-loop streams with no think time, so they are not users; they show where one L4 saturates and that Modal's overhead is small next to that.
5. One request failed via Modal at 48 streams (`ReadTimeout`), none direct: a rare event, consistent with a queue that has no deadline.

## 3. Consequence for the design (note 33)
- The capacity edges of note 30 (225 / 640 / 1200 users, measured in the container) stand as the engine's limit; through Modal the budget for TTFT shrinks by ~0.15 s (same region) to ~0.5 s (cross region). With the 1 s target the edges are an upper bound; pin the region and keep TTFT p95 headroom, or re-measure the user edge through the gateway (a full capacity search through Modal: ~$1+ per level, not done).
- No change of structure: still one URL per pool, queue and slots in our gateway, `follow_redirects`, pinned region added to the pool definition.
- The new `@app.server()` API (the old Flash decorator failed, note 36) is the way to try to cut the entry overhead; it is worth a test only if the 0.13-0.5 s matters for the company's target.

## 4. Caveats
- One run per cell; the two runs differ in region, account and level length, so they are not pooled. p95 values are noisy.
- Run A's direct numbers were lost except level 8 (a driver bug printed only 300 characters and crashed before saving; fixed: results are saved after every step). Run B is the complete pair.
- Cost of S7: backup ~$0.75 (one failed attempt: a missing PATH for ninja made the container restart in a loop, and a first partial run), main ~$0.31. Credit left now: backup ~$0.49, main ~$0.40.

# 14 — Sessions #10a/#10b (Modal L40S): rough max capacity, and why SGLang falls off a cliff

*2026-10-11 · PARTIAL: the user stopped both searches after ~60 min ("roughly is enough"). No final report, no summary,
no confirm level. All numbers re-computed from `levels/U=*.parquet|json` of the two runs (heavy files on HF, see `HF.txt`);
server-log numbers from `validate/server.log` (HF; read on the laptop, not in git). Plans: `capacity-l40s-sglang` / `-vllm` (PR #83).*

std = standard SLO (TTFT 1.0 s, rag/code 2.0 s, TPOT 50 ms); relaxed 2.0 / 4.0 s / 100 ms; strict 0.5 / 1.0 s / 30 ms.
Attainment = share of ALL requests inside the SLO. Same one L40S (46 GB), FP8 model + FP8 KV, real think time, 10-min levels.

## 1. Results

```
 SGLang chunk 256                                      TTFT p90   TPOT p90   tok/s   client lag p99 / max
   U     n    std    relaxed  strict
  450   722   1.000  1.000    0.988      (9a)  reused      -          -        115
  900  1500   0.999  1.000    0.956      (9a)  reused      -          -        256
 1350  2204   0.982  1.000    0.886      (9a)  reused    0.69 s       -        367
 1434  2371   0.914  0.990    0.696      0.0 s -> 1.24 s     21 ms    371     38 ms / 0.24 s
 1518  2574   0.849  0.964    0.617                1.66 s     22 ms    415     37 ms / 0.22 s
 1687  2818   0.733  0.918    0.473                2.28 s     22 ms    435     37 ms / 0.21 s
 2025  3148   0.000  0.000    0.000               28.8  s     27 ms    493     49 ms / 0.24 s   <- cliff
 2700  3403   0.000  0.000    0.000              107    s     26 ms    522     48 ms / 14.6 s   <- INVALID (client stall)

 vLLM triton 256
  450   721   1.000  1.000    0.983      (9b)  reused
  900  1499   0.998  1.000    0.945      (9b)  reused
 1350  2203   0.985  1.000    0.881      (9b)  reused    0.68 s       -        368
 1518  2579   0.959  0.998    0.801                0.88 s     18 ms    419     29 ms / 0.22 s
 1602  2659   0.934  0.991    0.773                1.05 s     19 ms    424     30 ms / 0.24 s
 1687  2823   0.883  0.982    0.649                1.35 s     19 ms    438     30 ms / 0.18 s
 2025  3428   0.667  0.896    0.428                2.51 s     20 ms    551     34 ms / 0.21 s
 2700  3794   0.000  0.000    0.000               50.2  s     20 ms    586     42 ms / 12.0 s   <- INVALID (client stall)
```

- 0-1 failed requests per level. Each new level has 2300-3800 requests (1 request = 0.03-0.04 pt).
- Order of the new levels (from server-log timing): 2700 -> 2025 -> 1687 -> then down (SGLang 1518, 1434; vLLM 1602, 1518).
  A 6th level had just started when the apps were stopped.
- U=2700: the load generator itself stalled (event-loop lag max 12-15 s), so the level says "overloaded", not a clean number.
  Server side the queue was also huge (SGLang 540 waiting, vLLM ~280), so overload is real, only the size is not trustworthy.
- tok/s keeps rising with U in both engines (SGLang 435 -> 493, vLLM 438 -> 551 from 1687 -> 2025): the GPU is not "full" in the
  note-11 sense; the limit is the prefill queue (section 3).

## 2. Capacity brackets and users per $ (rough, not exact)

```
 tier                  SGLang chunk 256               vLLM triton 256
 standard >= 0.90      1434-1518  (~1450 interp.)     1602-1687  (~1650 interp.)      vLLM ~10-14 % more
 relaxed  >= 0.90      1687-2025                      1687-2025  (0.896 at 2025: borderline, ~2000)
 strict   >= 0.90      ~1260 (interpolated in note 10/11, below the measured 1350 = 0.886)

 users per $/h (standard, rough)
 L4   Lightning ~$0.79/h   U ~260 / ~320     ->  ~330 / ~400
 L40S Modal     ~$2.30/h   U ~1450 / ~1650   ->  ~630 / ~720
 L40S vs L4:  capacity ~5.2-5.6x, price ~2.9x  ->  ~1.8-1.9x more users per $/h
```

- Bracket = last level inside + first level outside; "~" values are straight-line interpolation between two noisy points (+-60 users).
- **Note (2026-11-01, Step 198):** the report uses the levels that held, 1602 / 1434 = 1.12, "about 12 %"; the "~10-14 %" above compares interpolated values.
- One 1xL40S replaces ~5 L4 for the standard SLO; the price per user is better, but not 5x better.

## 3. The SGLang cliff: 0.918 relaxed at U 1687 -> 0.000 at U 2025

Facts (server log of 10a around U=2025, 15:13-15:22 UTC; client files):

```
 SGLang 10a, one level each (server.log)           U 1434   U 1518   U 1687   U 2025   U 2700
 waiting queue (#queue-req) per-min mean / max      ~2 / 22  ~3 / 19  ~3 / 20  ~80-140 / 153  ~140-510 / 539
 running requests (mean)                            ~6       ~7       ~8       ~12      ~11
 KV token usage max (pool 521,720 tokens)           7 %      12 %     8 %      11 %     9 %
 new prefill tokens per s (log, avg of level)       6.5k     7.6k     8.6k     9.8k     ~10.4k
 prefix-cache hit (log)                             11 %     12 %     11 %     7 %      0.4 %
 GPU util mean                                      85 %     83 %     83 %     74 %     75 %
 client: in-flight requests p50 / max               -        9 / 29   12 / 31  124 / 165  381 / 552
 client: TTFT p50 by quarter of the level (s)       -        .76 .54 .41 .40   .90 .84 .84 .48   21 27 23 18   45 68 80 106
```

- No KV exhaustion: usage max 12 % of the pool in every level. No retract / preempt, no OOM, no "pool is full" in 144k log lines (the only
  "OOM" hits are Triton-kernel load warnings at start). `max_running_requests` = 2048, decode CUDA graphs cover bs <= 32 and
  running was <= 24, so decode ran in graph mode 100 % of the time. Prefill is chunked at 256 tokens (the config under test).
- At U 2025 the queue holds ~80-150 requests for the whole level (flat, not exploding like 2700), TTFT p50 18-27 s.
  Little's law check: ~124 in flight / ~5.2 requests per s completed = ~24 s, matches TTFT p50 21-27 s. This is a closed-loop
  saturation: users wait in the queue, so the queue stops growing at about the number of users that are waiting.
- The scheduler iterates ~40 times per s (2400-2700 prefill-batch lines per min), almost every batch is a full 256-token chunk:
  ~9.8-10.4k new prompt tokens per s is the most SGLang does here. At U 1687 it needed 8.6k (84 % of that), at U 2025 the
  offered load is ~10.5k prompt tokens per s (new + cached), i.e. above it. Before that point TTFT p90 grows slowly (1.24 -> 1.66 -> 2.28 s);
  after it the queue is never empty and TTFT jumps to ~29 s. That is the "cliff": a queue near 100 % utilization, not a new failure.
- vLLM, same 256-token chunk (`--max-num-batched-tokens 256`), same load: its log says it served 12.3-13.2k prompt tokens per s when saturated
  (U 2700, queue 150-320, no preemptions, KV usage max 8 %). At U 2025 it needed ~10k per s = ~80 % of that, so it only has a mild queue
  (waiting mean < 13, TTFT p90 2.5 s, std 0.667). Its own wall is further up, between 2025 and 2700.
- Other differences: SGLang cache hit falls 11-12 % -> 7 % at U 2025 (vLLM stays ~10 %); GPU util at saturation is 74 % in SGLang vs 93 % in vLLM.

Best-supported explanation (fairly sure, ~75 %): prefill throughput at chunk 256 saturates between U 1687 and 2025 for SGLang (~10k tokens/s),
while vLLM's ceiling is ~25 % higher (~13k). Past the ceiling the queue never drains and TTFT explodes; vLLM only looks gradual because
U 2025 is still below its ceiling (it also collapses at 2700, TTFT p90 50 s). The numbers above show the ceiling; the log proves that KV
memory, retraction and the decode graph were NOT the limit.

Hypotheses (not proven by these files):
- Why SGLang's chunk iteration is slower (~25 ms vs ~19 ms per 256 tokens): lower GPU util (74 % vs 93 %) suggests host-side gaps
  (scheduler / one tokenizer process / mixed-chunk batching), not GPU compute. A per-iteration profile or `--tokenizer-worker-num` /
  larger `--chunked-prefill-size` test would tell; not measured here (chunk 512/1024 were worse on L4, CHANGELOG step 4f/4g).
- Lower cache hit at U 2025 may come from long queue delays changing which turns are in the radix tree at send time; it adds ~4 pt of
  extra prefill work but does not explain the cliff alone.
- SGLang's U=2025 could sit just above the wall: a level at ~1800-1900 would show whether it is a sharp edge or a steep slope (not run).
- Client limit is NOT the cause at 2025: lag p99 49 ms, max 0.24 s (only 2700 stalled).

## 4. Caveats

- PARTIAL run by the user's choice: 5 finished levels per engine (+ a 6th just started), no confirm, no final bracket from the harness.
  Brackets above are read by hand from the level files.
- Near the edge levels are knife-edge: +-2-3 pt noise (one seed per level, 2300-2800 requests); relaxed 0.896 (vLLM 2025) vs 0.90 is a tie.
- U=2700 is invalid for both engines (client stalls 12-15 s). U=2025 SGLang client lag was normal (p99 49 ms).
- Known levels 450 / 900 / 1350 come from runs 9a / 9b (same config, other containers, earlier the same day); not re-measured.
- L40S numbers are Modal on one GPU type; L4 numbers are Lightning; price per hour is the list price at the time (~$2.3 vs $0.79).
- "Users per $" ignores idle time, startup (vLLM cold start ~9 min) and Modal credit vs Lightning credit differences.

## 5. Ops

- (a) Cost: both searches ran ~1.0 h (14:57 -> ~15:57 UTC) and measured 5 new levels each, ~12 min per level including warm-up and
  drain, so ~$4.6 for the two instead of ~$9 for the planned 6-12 levels + confirm (~1.3-2.7 h each).
- (b) Lesson: ask for the tolerance and the budget up front. For a "rough" answer use a coarser `rel_tol` (0.15-0.2) and shorter windows
  (5 min), and start with a point below the expected wall; the search began at 2700 (invalid) and 2025, both above the SGLang wall, ~25 min per engine before the useful levels began.
- (c) Laptop network: the IPv6 route to pypi.org and huggingface.co black-holes. (1) the Lightning SDK import hung on its PyPI
  version check; fix: `LIGHTNING_DISABLE_VERSION_CHECK=1`. (2) the HF upload hung; fix used: IPv4-only name resolution via a
  `sitecustomize.py` on `PYTHONPATH`. Suggested small follow-up PR (not done here): set the env var in the Makefile / docs/ops runbook, and
  document the IPv4-only trick for `data-push` / `push-run`.

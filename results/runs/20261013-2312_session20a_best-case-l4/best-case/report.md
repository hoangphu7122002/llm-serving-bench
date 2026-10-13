# Best-case throughput (closed loop, no think time)

Prompts 100-200 tokens, max_tokens 256 (ignore_eos), C clients each re-sending at once; 15 s warm-up + 60 s measured per level.

Bandwidth ceiling (single stream): 4 GB FP8 weights / 300 GB/s = ~75 tok/s per stream. Aggregate tok/s above this needs batching (C > 1).

## vllm  (peak aggregate 2569.6 tok/s)

| C | agg tok/s | per-stream tok/s | decode tok/s (1/TPOT p50) | TTFT p50 / p90 ms | TPOT p50 / p90 ms | ok | failed | short |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 1 | 43.3 | 43.3 | 43.4 | 43 / 45 | 23.0 / 23.3 | 10 | 0 | 0 |
| 4 | 168.5 | 42.1 | 42.7 | 99 / 112 | 23.4 / 23.5 | 40 | 0 | 0 |
| 16 | 615.5 | 38.5 | 39.1 | 119 / 151 | 25.6 / 25.7 | 144 | 0 | 0 |
| 32 | 1103.2 | 34.5 | 35.2 | 138 / 182 | 28.4 / 28.5 | 273 | 0 | 0 |
| 64 | 1811.3 | 28.3 | 29.1 | 201 / 249 | 34.4 / 34.7 | 448 | 0 | 0 |
| 128 | 2569.6 | 20.1 | 20.6 | 351 / 910 | 48.4 / 49.0 | 563 | 0 | 0 |

## sglang  (peak aggregate 1752.6 tok/s)

| C | agg tok/s | per-stream tok/s | decode tok/s (1/TPOT p50) | TTFT p50 / p90 ms | TPOT p50 / p90 ms | ok | failed | short |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 1 | 46.4 | 46.4 | 46.7 | 59 / 63 | 21.4 / 21.5 | 11 | 0 | 2 |
| 4 | 180.4 | 45.1 | 45.8 | 101 / 114 | 21.8 / 21.9 | 44 | 0 | 1 |
| 16 | 641.4 | 40.1 | 40.7 | 119 / 138 | 24.6 / 24.7 | 144 | 0 | 8 |
| 32 | 1122.4 | 35.1 | 35.8 | 133 / 182 | 28.0 / 28.2 | 272 | 0 | 25 |
| 64 | 865.8 | 13.5 | 13.8 | 260 / 339 | 72.4 / 73.8 | 193 | 0 | 14 |
| 128 | 1752.6 | 13.7 | 14.2 | 519 / 1520 | 70.6 / 75.2 | 415 | 0 | 18 |

`short` = successful requests with fewer than max_tokens streamed chunks (the engine stopped early). An upper bound: real traffic has longer prompts and think time (note 21).

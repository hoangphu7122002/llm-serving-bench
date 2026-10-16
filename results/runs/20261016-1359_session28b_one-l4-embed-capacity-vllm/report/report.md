# GPU session 20261016-1359_session28b_one-l4-embed-capacity-vllm

Code: `723f268`

## Steps

```
record ok 22 s
probe ok 1219 s
```

## Embedding probe (alone on the GPU, closed loop)

| variant | request | concurrency | status | n | n_failed | calls_per_s | inputs_per_s | tokens_per_s | p50_ms | p95_ms | p99_ms | max_ms | window_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vllm | batch | 1 | ok | 104 | 0 | 1.73 | 55.5 | 28397 | 571.4 | 589.3 | 591.5 | 593.4 | 60.0 |
| vllm | batch | 2 | ok | 123 | 0 | 2.05 | 65.6 | 33587 | 974.8 | 982.0 | 983.0 | 988.5 | 60.0 |
| vllm | batch | 4 | ok | 123 | 0 | 2.05 | 65.6 | 33583 | 1968.3 | 2426.9 | 2432.7 | 2437.6 | 60.0 |
| vllm | batch | 8 | ok | 124 | 0 | 2.07 | 66.1 | 33846 | 3885.7 | 3899.0 | 3904.6 | 3906.5 | 60.0 |
| vllm | batch | 16 | ok | 124 | 0 | 2.07 | 66.1 | 33854 | 7767.8 | 7783.8 | 7790.1 | 7791.5 | 60.0 |
| vllm | batch | 32 | ok | 124 | 0 | 2.07 | 66.1 | 33856 | 15570.2 | 15590.4 | 15725.4 | 15756.4 | 60.0 |
| vllm | batch | 64 | ok | 124 | 0 | 2.07 | 66.1 | 33850 | 31019.7 | 31093.7 | 31195.6 | 31229.9 | 60.0 |
| vllm | single | 1 | ok | 1522 | 0 | 33.82 | 33.8 | 17316 | 29.3 | 31.9 | 33.6 | 43.3 | 45.0 |
| vllm | single | 2 | ok | 2316 | 0 | 51.47 | 51.5 | 26350 | 38.6 | 40.8 | 42.5 | 47.3 | 45.0 |
| vllm | single | 4 | ok | 3094 | 0 | 68.75 | 68.8 | 35201 | 58.2 | 60.5 | 61.5 | 67.8 | 45.0 |
| vllm | single | 8 | ok | 2970 | 0 | 66.0 | 66.0 | 33790 | 130.7 | 143.3 | 148.3 | 162.9 | 45.0 |
| vllm | single | 16 | ok | 3043 | 0 | 67.62 | 67.6 | 34621 | 236.8 | 245.4 | 250.4 | 314.3 | 45.0 |
| vllm | single | 32 | ok | 2912 | 0 | 64.71 | 64.7 | 33130 | 496.3 | 515.4 | 525.6 | 534.7 | 45.0 |
| vllm | single | 64 | ok | 2889 | 0 | 64.14 | 64.1 | 32840 | 999.5 | 1053.8 | 1071.5 | 1099.6 | 45.0 |
| vllm | single | 128 | ok | 1994 | 1 | 44.18 | 44.2 | 22621 | 2272.0 | 7243.0 | 8280.6 | 9384.5 | 45.1 |
| vllm | single | 256 | ok | 1955 | 1 | 42.92 | 42.9 | 21974 | 5637.7 | 11601.1 | 13338.2 | 14487.5 | 45.5 |

- `vllm` batch: p95 <= 100 ms, 0 failed: no level; saturation: 33856 tokens/s, 66.1 inputs/s at C = 32

- `vllm` single: p95 <= 100 ms, 0 failed: 68.75 calls/s, 35201 tokens/s at C = 4 (p95 60.5 ms); saturation: 35201 tokens/s, 68.8 inputs/s at C = 4

## Quality (F7): not run

## Capacity (F8): not run

## Validation: not run

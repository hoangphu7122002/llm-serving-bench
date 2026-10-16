# GPU session 20261016-1425_session28a_one-l4-embed-capacity-sglang

Code: `723f268`

## Steps

```
record ok 20 s
probe ok 1181 s
```

## Embedding probe (alone on the GPU, closed loop)

| variant | request | concurrency | status | n | n_failed | calls_per_s | inputs_per_s | tokens_per_s | p50_ms | p95_ms | p99_ms | max_ms | window_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sglang | batch | 1 | ok | 119 | 0 | 1.98 | 63.4 | 32482 | 505.3 | 514.3 | 517.3 | 523.4 | 60.0 |
| sglang | batch | 2 | ok | 134 | 0 | 2.23 | 71.4 | 36572 | 898.3 | 905.6 | 976.2 | 1011.3 | 60.0 |
| sglang | batch | 4 | ok | 131 | 0 | 2.18 | 69.8 | 35753 | 1834.0 | 1845.7 | 1956.1 | 1963.9 | 60.0 |
| sglang | batch | 8 | ok | 131 | 0 | 2.18 | 69.9 | 35763 | 3667.7 | 3790.5 | 3803.5 | 3820.2 | 60.0 |
| sglang | batch | 16 | ok | 134 | 0 | 2.23 | 71.4 | 36580 | 7172.7 | 7285.7 | 7288.4 | 7288.8 | 60.0 |
| sglang | batch | 32 | ok | 134 | 0 | 2.23 | 71.4 | 36572 | 14374.8 | 14495.4 | 14509.9 | 14952.0 | 60.0 |
| sglang | batch | 64 | ok | 134 | 0 | 2.23 | 71.5 | 36591 | 28707.8 | 28850.0 | 30525.0 | 31108.6 | 60.0 |
| sglang | single | 1 | ok | 1735 | 0 | 38.55 | 38.6 | 19740 | 25.8 | 28.0 | 29.4 | 31.0 | 45.0 |
| sglang | single | 2 | ok | 2166 | 0 | 48.13 | 48.1 | 24643 | 41.8 | 45.7 | 48.2 | 52.4 | 45.0 |
| sglang | single | 4 | ok | 2690 | 0 | 59.77 | 59.8 | 30604 | 66.7 | 82.4 | 87.3 | 100.4 | 45.0 |
| sglang | single | 8 | ok | 2930 | 0 | 65.11 | 65.1 | 33335 | 122.8 | 126.9 | 130.1 | 179.0 | 45.0 |
| sglang | single | 16 | ok | 3073 | 0 | 68.28 | 68.3 | 34961 | 234.6 | 239.2 | 242.8 | 287.1 | 45.0 |
| sglang | single | 32 | ok | 3133 | 0 | 69.62 | 69.6 | 35644 | 458.8 | 478.8 | 548.0 | 599.2 | 45.0 |
| sglang | single | 64 | ok | 3203 | 0 | 71.17 | 71.2 | 36441 | 896.9 | 931.5 | 1008.7 | 1148.2 | 45.0 |
| sglang | single | 128 | ok | 3202 | 0 | 71.15 | 71.2 | 36429 | 1796.2 | 1811.0 | 1910.5 | 1928.2 | 45.0 |
| sglang | single | 256 | ok | 2184 | 0 | 48.51 | 48.5 | 24837 | 4236.4 | 13479.1 | 19264.9 | 30075.1 | 45.0 |

- `sglang` batch: p95 <= 100 ms, 0 failed: no level; saturation: 36591 tokens/s, 71.5 inputs/s at C = 64

- `sglang` single: p95 <= 100 ms, 0 failed: 59.77 calls/s, 30604 tokens/s at C = 4 (p95 82.4 ms); saturation: 36441 tokens/s, 71.2 inputs/s at C = 64

## Quality (F7): not run

## Capacity (F8): not run

## Validation: not run

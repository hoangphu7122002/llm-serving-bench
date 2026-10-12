# GPU session 20261012-0003_session12b_final-l4-vllm

## Steps

```
validate ok 3988 s
```

## Probe (F6): not run

## Quality (F7): not run

## Capacity (F8): not run

## Final configuration: 2 levels (U = 320..615), 3 repeats each (seeds 1, 2, 3), real think time

attainment = share of requests meeting the tier's SLO. A repeat = the same load with another seed (another request stream), so the spread over the repeats is the measurement noise. mean ± sd uses the sample sd (n − 1). **Capacity edge rule:** a tier's edge HOLDS at a level when mean − sd >= 0.90, else it FAILS (a single repeat has no sd: judged on the mean, marked).

status: ok

### Attainment per tier (mean ± sd over the repeats)

| U | tier | repeats | mean ± sd | min | max | capacity edge |
|---|---|---|---|---|---|---|
| 320 | strict | 3 | 0.535 ± 0.069 | 0.457 | 0.587 | fails |
| 320 | standard | 3 | 0.861 ± 0.045 | 0.811 | 0.898 | fails |
| 320 | relaxed | 3 | 0.961 ± 0.039 | 0.916 | 0.989 | holds |
| 615 | strict | 3 | 0.169 ± 0.085 | 0.117 | 0.267 | fails |
| 615 | standard | 3 | 0.565 ± 0.144 | 0.464 | 0.731 | fails |
| 615 | relaxed | 3 | 0.802 ± 0.101 | 0.736 | 0.919 | fails |

### Capacity edge per tier

| tier | largest U that holds | next U (fails) |
|---|---|---|
| strict | – | 320 |
| standard | – | 320 |
| relaxed | 320 | 615 |

### Attainment per class (mean ± sd over the repeats)

class attainment = share of that class's requests meeting the tier's SLO (failures = misses)

| U | tier | chat | rag | code |
|---|---|---|---|---|
| 320 | strict | 0.570 ± 0.062 | 0.415 ± 0.058 | 0.561 ± 0.092 |
| 320 | standard | 0.842 ± 0.029 | 0.875 ± 0.092 | 0.907 ± 0.044 |
| 320 | relaxed | 0.959 ± 0.026 | 0.956 ± 0.077 | 0.976 ± 0.042 |
| 615 | strict | 0.159 ± 0.097 | 0.119 ± 0.054 | 0.258 ± 0.089 |
| 615 | standard | 0.538 ± 0.171 | 0.574 ± 0.089 | 0.641 ± 0.137 |
| 615 | relaxed | 0.752 ± 0.134 | 0.864 ± 0.058 | 0.889 ± 0.060 |

### Every repeat

| U | seed | strict | standard | relaxed | n | client lag p99 ms |
|---|---|---|---|---|---|---|
| 320 | 1 | 0.45714285714285713 | 0.8111111111111111 | 0.9158730158730158 | 630 | 22.21 |
| 320 | 2 | 0.5620300751879699 | 0.8984962406015038 | 0.9887218045112782 | 532 | 21.09 |
| 320 | 3 | 0.5867768595041323 | 0.871900826446281 | 0.9772727272727273 | 484 | 11.93 |
| 615 | 1 | 0.12371134020618557 | 0.4639175257731959 | 0.7357075913776945 | 1067 | 40.73 |
| 615 | 2 | 0.11689497716894977 | 0.5013698630136987 | 0.7515981735159817 | 1095 | 34.26 |
| 615 | 3 | 0.26696329254727474 | 0.7308120133481646 | 0.9187986651835373 | 899 | 33.36 |

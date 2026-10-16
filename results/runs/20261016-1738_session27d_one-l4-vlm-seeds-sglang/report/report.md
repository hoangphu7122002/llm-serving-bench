# GPU session 20261016-1738_session27d_one-l4-vlm-seeds-sglang

## Steps

```
validate ok 2042 s
```

## Probe (F6): not run

## Quality (F7): not run

## Capacity (F8): not run

## Final configuration: 1 levels (U = 350..350), 3 repeats each (seeds 1, 2, 3), real think time

attainment = share of requests meeting the tier's SLO. A repeat = the same load with another seed (another request stream), so the spread over the repeats is the measurement noise. mean ± sd uses the sample sd (n − 1). **Capacity edge rule:** a tier's edge HOLDS at a level when mean − sd >= 0.90, else it FAILS (a single repeat has no sd: judged on the mean, marked).

status: ok

### Attainment per tier (mean ± sd over the repeats)

| U | tier | repeats | mean ± sd | reject rate | min | max | capacity edge |
|---|---|---|---|---|---|---|---|
| 350 | strict | 3 | 0.042 ± 0.023 | 0.000 ± 0.000 | 0.023 | 0.067 | fails |
| 350 | standard | 3 | 0.971 ± 0.038 | 0.000 ± 0.000 | 0.928 | 0.995 | holds |
| 350 | relaxed | 3 | 0.998 ± 0.002 | 0.000 ± 0.000 | 0.997 | 1.000 | holds |

reject rate = share of requests refused with 503 by admission control; they count as FAILED in the attainment (denominator = every request sent). The attainment of admitted requests alone is never a verdict.

### Capacity edge per tier

| tier | largest U that holds | next U (fails) |
|---|---|---|
| strict | – | 350 |
| standard | 350 | – |
| relaxed | 350 | – |

### Attainment per class (mean ± sd over the repeats)

class attainment = share of that class's requests meeting the tier's SLO (failures = misses)

| U | tier | vlm |
|---|---|---|
| 350 | strict | 0.042 ± 0.023 |
| 350 | standard | 0.971 ± 0.038 |
| 350 | relaxed | 0.998 ± 0.002 |

### Every repeat

| U | seed | strict | standard | relaxed | reject rate | n | client lag p99 ms |
|---|---|---|---|---|---|---|---|
| 350 | 1 | 0.037606837606837605 | 0.9914529914529915 | 0.9965811965811966 | 0.000 | 585 | 62.08 |
| 350 | 2 | 0.02254428341384863 | 0.927536231884058 | 1.0 | 0.000 | 621 | 64.07 |
| 350 | 3 | 0.06727272727272728 | 0.9945454545454545 | 0.9981818181818182 | 0.000 | 550 | 59.13 |

WARNING: client lag p99 = 62 ms (max 573 ms) at U = 350: the load generator may be the bottleneck, TTFT / TPOT include client delay

WARNING: client lag p99 = 64 ms (max 204 ms) at U = 350: the load generator may be the bottleneck, TTFT / TPOT include client delay

WARNING: client lag p99 = 59 ms (max 125 ms) at U = 350: the load generator may be the bottleneck, TTFT / TPOT include client delay

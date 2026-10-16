# GPU session 20261016-1816_session27e_one-l4-vlm-seeds-vllm

## Steps

```
validate ok 2077 s
```

## Probe (F6): not run

## Quality (F7): not run

## Capacity (F8): not run

## Final configuration: 1 levels (U = 300..300), 3 repeats each (seeds 1, 2, 3), real think time

attainment = share of requests meeting the tier's SLO. A repeat = the same load with another seed (another request stream), so the spread over the repeats is the measurement noise. mean ± sd uses the sample sd (n − 1). **Capacity edge rule:** a tier's edge HOLDS at a level when mean − sd >= 0.90, else it FAILS (a single repeat has no sd: judged on the mean, marked).

status: ok

### Attainment per tier (mean ± sd over the repeats)

| U | tier | repeats | mean ± sd | reject rate | min | max | capacity edge |
|---|---|---|---|---|---|---|---|
| 300 | strict | 3 | 0.096 ± 0.043 | 0.000 ± 0.000 | 0.058 | 0.143 | fails |
| 300 | standard | 3 | 1.000 ± 0.000 | 0.000 ± 0.000 | 1.000 | 1.000 | holds |
| 300 | relaxed | 3 | 1.000 ± 0.000 | 0.000 ± 0.000 | 1.000 | 1.000 | holds |

reject rate = share of requests refused with 503 by admission control; they count as FAILED in the attainment (denominator = every request sent). The attainment of admitted requests alone is never a verdict.

### Capacity edge per tier

| tier | largest U that holds | next U (fails) |
|---|---|---|
| strict | – | 300 |
| standard | 300 | – |
| relaxed | 300 | – |

### Attainment per class (mean ± sd over the repeats)

class attainment = share of that class's requests meeting the tier's SLO (failures = misses)

| U | tier | vlm |
|---|---|---|
| 300 | strict | 0.096 ± 0.043 |
| 300 | standard | 1.000 ± 0.000 |
| 300 | relaxed | 1.000 ± 0.000 |

### Every repeat

| U | seed | strict | standard | relaxed | reject rate | n | client lag p99 ms |
|---|---|---|---|---|---|---|---|
| 300 | 1 | 0.1425531914893617 | 1.0 | 1.0 | 0.000 | 470 | 57.53 |
| 300 | 2 | 0.08782435129740519 | 1.0 | 1.0 | 0.000 | 501 | 57.89 |
| 300 | 3 | 0.05825242718446602 | 1.0 | 1.0 | 0.000 | 515 | 60.17 |

WARNING: client lag p99 = 58 ms (max 460 ms) at U = 300: the load generator may be the bottleneck, TTFT / TPOT include client delay

WARNING: client lag p99 = 58 ms (max 113 ms) at U = 300: the load generator may be the bottleneck, TTFT / TPOT include client delay

WARNING: client lag p99 = 60 ms (max 126 ms) at U = 300: the load generator may be the bottleneck, TTFT / TPOT include client delay

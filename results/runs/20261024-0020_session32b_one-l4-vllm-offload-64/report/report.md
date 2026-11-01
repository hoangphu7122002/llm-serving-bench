# GPU session 20261024-0020_session32b_one-l4-vllm-offload-64

## Steps

```
validate ok 2470 s
```

## Probe (F6): not run

## Quality (F7): not run

## Capacity (F8): not run

## Final configuration: 1 levels (U = 320..320), 1 repeats each (seeds 1), real think time

attainment = share of requests meeting the tier's SLO. A repeat = the same load with another seed (another request stream), so the spread over the repeats is the measurement noise. mean ± sd uses the sample sd (n − 1). **Capacity edge rule:** a tier's edge HOLDS at a level when mean − sd >= 0.90, else it FAILS (a single repeat has no sd: judged on the mean, marked).

status: ok

### Attainment per tier (mean ± sd over the repeats)

| U | tier | repeats | mean ± sd | reject rate | min | max | capacity edge |
|---|---|---|---|---|---|---|---|
| 320 | strict | 1 | 0.603 ± – | 0.000 ± – | 0.603 | 0.603 | fails (single run, no sd) |
| 320 | standard | 1 | 0.915 ± – | 0.000 ± – | 0.915 | 0.915 | holds (single run, no sd) |
| 320 | relaxed | 1 | 0.981 ± – | 0.000 ± – | 0.981 | 0.981 | holds (single run, no sd) |

reject rate = share of requests refused with 503 by admission control; they count as FAILED in the attainment (denominator = every request sent). The attainment of admitted requests alone is never a verdict.

### Capacity edge per tier

| tier | largest U that holds | next U (fails) |
|---|---|---|
| strict | – | 320 |
| standard | 320 | – |
| relaxed | 320 | – |

### Attainment per class (mean ± sd over the repeats)

class attainment = share of that class's requests meeting the tier's SLO (failures = misses)

| U | tier | chat | rag | code |
|---|---|---|---|---|
| 320 | strict | 0.626 ± – | 0.500 ± – | 0.603 ± – |
| 320 | standard | 0.895 ± – | 0.942 ± – | 1.000 ± – |
| 320 | relaxed | 0.974 ± – | 1.000 ± – | 1.000 ± – |

### Every repeat

| U | seed | strict | standard | relaxed | reject rate | prefix hit | n | client lag p99 ms |
|---|---|---|---|---|---|---|---|---|
| 320 | 1 | 0.6029684601113172 | 0.9146567717996289 | 0.9814471243042672 | 0.000 | 0.348 | 539 | 8.9 |

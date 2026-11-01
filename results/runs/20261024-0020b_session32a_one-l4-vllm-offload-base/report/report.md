# GPU session 20261024-0020b_session32a_one-l4-vllm-offload-base

## Steps

```
validate ok 2143 s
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
| 320 | strict | 1 | 0.575 ± – | 0.000 ± – | 0.575 | 0.575 | fails (single run, no sd) |
| 320 | standard | 1 | 0.904 ± – | 0.000 ± – | 0.904 | 0.904 | holds (single run, no sd) |
| 320 | relaxed | 1 | 0.989 ± – | 0.000 ± – | 0.989 | 0.989 | holds (single run, no sd) |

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
| 320 | strict | 0.577 ± – | 0.500 ± – | 0.667 ± – |
| 320 | standard | 0.897 ± – | 0.884 ± – | 0.968 ± – |
| 320 | relaxed | 0.985 ± – | 1.000 ± – | 1.000 ± – |

### Every repeat

| U | seed | strict | standard | relaxed | reject rate | prefix hit | n | client lag p99 ms |
|---|---|---|---|---|---|---|---|---|
| 320 | 1 | 0.575139146567718 | 0.9035250463821892 | 0.9888682745825603 | 0.000 | 0.233 | 539 | 11.79 |

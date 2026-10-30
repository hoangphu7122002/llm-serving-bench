# GPU session 20261030-1231_session34b_one-l4-soak-200

## Steps

```
validate ok 3812 s
```

## Probe (F6): not run

## Quality (F7): not run

## Capacity (F8): not run

## Final configuration: 1 levels (U = 200..200), 1 repeats each (seeds 1), real think time

attainment = share of requests meeting the tier's SLO. A repeat = the same load with another seed (another request stream), so the spread over the repeats is the measurement noise. mean ± sd uses the sample sd (n − 1). **Capacity edge rule:** a tier's edge HOLDS at a level when mean − sd >= 0.90, else it FAILS (a single repeat has no sd: judged on the mean, marked).

status: ok

### Attainment per tier (mean ± sd over the repeats)

| U | tier | repeats | mean ± sd | reject rate | min | max | capacity edge |
|---|---|---|---|---|---|---|---|
| 200 | strict | 1 | 0.695 ± – | 0.000 ± – | 0.695 | 0.695 | fails (single run, no sd) |
| 200 | standard | 1 | 0.923 ± – | 0.000 ± – | 0.923 | 0.923 | holds (single run, no sd) |
| 200 | relaxed | 1 | 0.983 ± – | 0.000 ± – | 0.983 | 0.983 | holds (single run, no sd) |

reject rate = share of requests refused with 503 by admission control; they count as FAILED in the attainment (denominator = every request sent). The attainment of admitted requests alone is never a verdict.

### Capacity edge per tier

| tier | largest U that holds | next U (fails) |
|---|---|---|
| strict | – | 200 |
| standard | 200 | – |
| relaxed | 200 | – |

### Attainment per class (mean ± sd over the repeats)

class attainment = share of that class's requests meeting the tier's SLO (failures = misses)

| U | tier | chat | rag | code |
|---|---|---|---|---|
| 200 | strict | 0.742 ± – | 0.570 ± – | 0.622 ± – |
| 200 | standard | 0.916 ± – | 0.933 ± – | 0.944 ± – |
| 200 | relaxed | 0.983 ± – | 0.987 ± – | 0.980 ± – |

### Every repeat

| U | seed | strict | standard | relaxed | reject rate | n | client lag p99 ms |
|---|---|---|---|---|---|---|---|
| 200 | 1 | 0.6950803701899659 | 0.922552362396493 | 0.9834388699464198 | 0.000 | 2053 | 3.03 |

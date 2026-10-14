# GPU session 20261014-1800_session18m_2x2-seeds_session18m_four-l4-length-2x2-seeds

Code: `cb33ca9`

## Steps

```
record ok 35 s
validate ok 1476 s
```

## Probe (F6): not run

## Quality (F7): not run

## Capacity (F8): not run

## Final configuration: 1 levels (U = 1200..1200), 2 repeats each (seeds 2, 3), real think time

attainment = share of requests meeting the tier's SLO. A repeat = the same load with another seed (another request stream), so the spread over the repeats is the measurement noise. mean ± sd uses the sample sd (n − 1). **Capacity edge rule:** a tier's edge HOLDS at a level when mean − sd >= 0.90, else it FAILS (a single repeat has no sd: judged on the mean, marked).

status: ok

### Attainment per tier (mean ± sd over the repeats)

| U | tier | repeats | mean ± sd | reject rate | min | max | capacity edge |
|---|---|---|---|---|---|---|---|
| 1200 | strict | 2 | 0.670 ± 0.045 | 0.000 ± 0.000 | 0.638 | 0.702 | fails |
| 1200 | standard | 2 | 0.923 ± 0.008 | 0.000 ± 0.000 | 0.918 | 0.929 | holds |
| 1200 | relaxed | 2 | 0.976 ± 0.003 | 0.000 ± 0.000 | 0.974 | 0.978 | holds |

reject rate = share of requests refused with 503 by admission control; they count as FAILED in the attainment (denominator = every request sent). The attainment of admitted requests alone is never a verdict.

### Capacity edge per tier

| tier | largest U that holds | next U (fails) |
|---|---|---|
| strict | – | 1200 |
| standard | 1200 | – |
| relaxed | 1200 | – |

### Attainment per class (mean ± sd over the repeats)

class attainment = share of that class's requests meeting the tier's SLO (failures = misses)

| U | tier | chat | rag | code |
|---|---|---|---|---|
| 1200 | strict | 0.726 ± 0.044 | 0.510 ± 0.066 | 0.671 ± 0.012 |
| 1200 | standard | 0.925 ± 0.004 | 0.898 ± 0.012 | 0.949 ± 0.017 |
| 1200 | relaxed | 0.977 ± 0.001 | 0.965 ± 0.007 | 0.984 ± 0.004 |

### Every repeat

| U | seed | strict | standard | relaxed | reject rate | n | client lag p99 ms |
|---|---|---|---|---|---|---|---|
| 1200 | 2 | 0.63805787150564 | 0.9176066699362433 | 0.973516429622364 | 0.000 | 2039 | 11.49 |
| 1200 | 3 | 0.7015789473684211 | 0.9289473684210526 | 0.9778947368421053 | 0.000 | 1900 | 5.75 |

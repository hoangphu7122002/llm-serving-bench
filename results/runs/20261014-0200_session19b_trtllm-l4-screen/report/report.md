# GPU session 20261014-0200_session19b_trtllm-l4-screen

Code: `400cf0d`

## Steps

```
record ok 14 s
smoke ok 249 s
validate ok 1425 s
```

## Probe (F6): not run

## Quality (F7): not run

## Capacity (F8): not run

## Final configuration: 2 levels (U = 260..320), 1 repeats each (seeds 1), real think time

attainment = share of requests meeting the tier's SLO. A repeat = the same load with another seed (another request stream), so the spread over the repeats is the measurement noise. mean ± sd uses the sample sd (n − 1). **Capacity edge rule:** a tier's edge HOLDS at a level when mean − sd >= 0.90, else it FAILS (a single repeat has no sd: judged on the mean, marked).

status: ok

### Attainment per tier (mean ± sd over the repeats)

| U | tier | repeats | mean ± sd | min | max | capacity edge |
|---|---|---|---|---|---|---|
| 260 | strict | 1 | 0.373 ± – | 0.373 | 0.373 | fails (single run, no sd) |
| 260 | standard | 1 | 0.667 ± – | 0.667 | 0.667 | fails (single run, no sd) |
| 260 | relaxed | 1 | 0.929 ± – | 0.929 | 0.929 | holds (single run, no sd) |
| 320 | strict | 1 | 0.317 ± – | 0.317 | 0.317 | fails (single run, no sd) |
| 320 | standard | 1 | 0.672 ± – | 0.672 | 0.672 | fails (single run, no sd) |
| 320 | relaxed | 1 | 0.907 ± – | 0.907 | 0.907 | holds (single run, no sd) |

### Capacity edge per tier

| tier | largest U that holds | next U (fails) |
|---|---|---|
| strict | – | 260 |
| standard | – | 260 |
| relaxed | 320 | – |

### Attainment per class (mean ± sd over the repeats)

class attainment = share of that class's requests meeting the tier's SLO (failures = misses)

| U | tier | chat | rag | code |
|---|---|---|---|---|
| 260 | strict | 0.415 ± – | 0.205 ± – | 0.453 ± – |
| 260 | standard | 0.739 ± – | 0.492 ± – | 0.663 ± – |
| 260 | relaxed | 0.915 ± – | 0.918 ± – | 0.989 ± – |
| 320 | strict | 0.338 ± – | 0.259 ± – | 0.320 ± – |
| 320 | standard | 0.709 ± – | 0.622 ± – | 0.615 ± – |
| 320 | relaxed | 0.894 ± – | 0.941 ± – | 0.910 ± – |

### Every repeat

| U | seed | strict | standard | relaxed | n | client lag p99 ms |
|---|---|---|---|---|---|---|
| 260 | 1 | 0.372848948374761 | 0.6673040152963671 | 0.9292543021032504 | 523 | 5.07 |
| 320 | 1 | 0.3170731707317073 | 0.6715447154471544 | 0.9073170731707317 | 615 | 9.49 |

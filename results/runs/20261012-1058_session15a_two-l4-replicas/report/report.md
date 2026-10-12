# GPU session 20261012-1058_session15a_two-l4-replicas

Code: `bbe441c`

## Steps

```
record ok 2 s
validate failed (exit 1) 1451 s
```

## Probe (F6): not run

## Quality (F7): not run

## Capacity (F8): not run

## Final configuration: 3 levels (U = 400..800), 1 repeats each (seeds 1), real think time

attainment = share of requests meeting the tier's SLO. A repeat = the same load with another seed (another request stream), so the spread over the repeats is the measurement noise. mean ± sd uses the sample sd (n − 1). **Capacity edge rule:** a tier's edge HOLDS at a level when mean − sd >= 0.90, else it FAILS (a single repeat has no sd: judged on the mean, marked).

status: fail — stopped early (deadline: 13 min left, a level needs ~13); only what was measured is shown

### Attainment per tier (mean ± sd over the repeats)

| U | tier | repeats | mean ± sd | min | max | capacity edge |
|---|---|---|---|---|---|---|
| 400 | strict | 1 | 0.719 ± – | 0.719 | 0.719 | fails (single run, no sd) |
| 400 | standard | 1 | 0.895 ± – | 0.895 | 0.895 | fails (single run, no sd) |
| 400 | relaxed | 1 | 0.942 ± – | 0.942 | 0.942 | holds (single run, no sd) |
| 520 | strict | 1 | 0.677 ± – | 0.677 | 0.677 | fails (single run, no sd) |
| 520 | standard | 1 | 0.921 ± – | 0.921 | 0.921 | holds (single run, no sd) |
| 520 | relaxed | 1 | 0.981 ± – | 0.981 | 0.981 | holds (single run, no sd) |
| 800 | strict | 1 | 0.462 ± – | 0.462 | 0.462 | fails (single run, no sd) |
| 800 | standard | 1 | 0.828 ± – | 0.828 | 0.828 | fails (single run, no sd) |
| 800 | relaxed | 1 | 0.971 ± – | 0.971 | 0.971 | holds (single run, no sd) |

### Capacity edge per tier

| tier | largest U that holds | next U (fails) |
|---|---|---|
| strict | – | 400 |
| standard | 520 | 800 |
| relaxed | 800 | – |

### Attainment per class (mean ± sd over the repeats)

class attainment = share of that class's requests meeting the tier's SLO (failures = misses)

| U | tier | chat | rag | code |
|---|---|---|---|---|
| 400 | strict | 0.770 ± – | 0.620 ± – | 0.685 ± – |
| 400 | standard | 0.893 ± – | 0.871 ± – | 0.926 ± – |
| 400 | relaxed | 0.950 ± – | 0.912 ± – | 0.953 ± – |
| 520 | strict | 0.709 ± – | 0.592 ± – | 0.667 ± – |
| 520 | standard | 0.906 ± – | 0.939 ± – | 0.948 ± – |
| 520 | relaxed | 0.976 ± – | 0.989 ± – | 0.989 ± – |
| 800 | strict | 0.432 ± – | 0.431 ± – | 0.587 ± – |
| 800 | standard | 0.788 ± – | 0.873 ± – | 0.900 ± – |
| 800 | relaxed | 0.953 ± – | 0.996 ± – | 1.000 ± – |

### Every repeat

| U | seed | strict | standard | relaxed | n | client lag p99 ms |
|---|---|---|---|---|---|---|
| 400 | 1 | 0.7193675889328063 | 0.8945981554677207 | 0.9420289855072463 | 759 | 26.52 |
| 520 | 1 | 0.6768361581920904 | 0.9209039548022598 | 0.9807909604519774 | 885 | 19.92 |
| 800 | 1 | 0.4620637329286798 | 0.8277693474962063 | 0.9711684370257967 | 1318 | 27.22 |

WARNING: 3 of 4 planned repeats were measured

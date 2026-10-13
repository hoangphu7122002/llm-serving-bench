# GPU session 20261013-2351_session15e_two-l4-length

Code: `a69791d`

## Steps

```
record ok 22 s
validate ok 1438 s
```

## Probe (F6): not run

## Quality (F7): not run

## Capacity (F8): not run

## Final configuration: 2 levels (U = 520..800), 1 repeats each (seeds 1), real think time

attainment = share of requests meeting the tier's SLO. A repeat = the same load with another seed (another request stream), so the spread over the repeats is the measurement noise. mean ± sd uses the sample sd (n − 1). **Capacity edge rule:** a tier's edge HOLDS at a level when mean − sd >= 0.90, else it FAILS (a single repeat has no sd: judged on the mean, marked).

status: ok

### Attainment per tier (mean ± sd over the repeats)

| U | tier | repeats | mean ± sd | min | max | capacity edge |
|---|---|---|---|---|---|---|
| 520 | strict | 1 | 0.587 ± – | 0.587 | 0.587 | fails (single run, no sd) |
| 520 | standard | 1 | 0.930 ± – | 0.930 | 0.930 | holds (single run, no sd) |
| 520 | relaxed | 1 | 0.985 ± – | 0.985 | 0.985 | holds (single run, no sd) |
| 800 | strict | 1 | 0.345 ± – | 0.345 | 0.345 | fails (single run, no sd) |
| 800 | standard | 1 | 0.824 ± – | 0.824 | 0.824 | fails (single run, no sd) |
| 800 | relaxed | 1 | 0.973 ± – | 0.973 | 0.973 | holds (single run, no sd) |

### Capacity edge per tier

| tier | largest U that holds | next U (fails) |
|---|---|---|
| strict | – | 520 |
| standard | 520 | 800 |
| relaxed | 800 | – |

### Attainment per class (mean ± sd over the repeats)

class attainment = share of that class's requests meeting the tier's SLO (failures = misses)

| U | tier | chat | rag | code |
|---|---|---|---|---|
| 520 | strict | 0.620 ± – | 0.475 ± – | 0.603 ± – |
| 520 | standard | 0.915 ± – | 0.939 ± – | 0.966 ± – |
| 520 | relaxed | 0.983 ± – | 0.989 ± – | 0.989 ± – |
| 800 | strict | 0.332 ± – | 0.315 ± – | 0.415 ± – |
| 800 | standard | 0.806 ± – | 0.862 ± – | 0.837 ± – |
| 800 | relaxed | 0.958 ± – | 0.996 ± – | 0.992 ± – |

### Every repeat

| U | seed | strict | standard | relaxed | n | client lag p99 ms |
|---|---|---|---|---|---|---|
| 520 | 1 | 0.5871040723981901 | 0.9298642533936652 | 0.9852941176470589 | 884 | 25.44 |
| 800 | 1 | 0.3445121951219512 | 0.8239329268292683 | 0.9725609756097561 | 1312 | 28.8 |

# GPU session 20261013-1823_session16e_two-l4-pd

Code: `f98e2f1`

## Steps

```
record ok 26 s
validate ok 3080 s
```

## Probe (F6): not run

## Quality (F7): not run

## Capacity (F8): not run

## Final configuration: 4 levels (U = 400..1100), 1 repeats each (seeds 1), real think time

attainment = share of requests meeting the tier's SLO. A repeat = the same load with another seed (another request stream), so the spread over the repeats is the measurement noise. mean ± sd uses the sample sd (n − 1). **Capacity edge rule:** a tier's edge HOLDS at a level when mean − sd >= 0.90, else it FAILS (a single repeat has no sd: judged on the mean, marked).

status: ok

### Attainment per tier (mean ± sd over the repeats)

| U | tier | repeats | mean ± sd | min | max | capacity edge |
|---|---|---|---|---|---|---|
| 400 | strict | 1 | 0.460 ± – | 0.460 | 0.460 | fails (single run, no sd) |
| 400 | standard | 1 | 0.736 ± – | 0.736 | 0.736 | fails (single run, no sd) |
| 400 | relaxed | 1 | 0.891 ± – | 0.891 | 0.891 | fails (single run, no sd) |
| 520 | strict | 1 | 0.360 ± – | 0.360 | 0.360 | fails (single run, no sd) |
| 520 | standard | 1 | 0.617 ± – | 0.617 | 0.617 | fails (single run, no sd) |
| 520 | relaxed | 1 | 0.833 ± – | 0.833 | 0.833 | fails (single run, no sd) |
| 800 | strict | 1 | 0.000 ± – | 0.000 | 0.000 | fails (single run, no sd) |
| 800 | standard | 1 | 0.000 ± – | 0.000 | 0.000 | fails (single run, no sd) |
| 800 | relaxed | 1 | 0.000 ± – | 0.000 | 0.000 | fails (single run, no sd) |
| 1100 | strict | 1 | 0.000 ± – | 0.000 | 0.000 | fails (single run, no sd) |
| 1100 | standard | 1 | 0.000 ± – | 0.000 | 0.000 | fails (single run, no sd) |
| 1100 | relaxed | 1 | 0.000 ± – | 0.000 | 0.000 | fails (single run, no sd) |

### Capacity edge per tier

| tier | largest U that holds | next U (fails) |
|---|---|---|
| strict | – | 400 |
| standard | – | 400 |
| relaxed | – | 400 |

### Attainment per class (mean ± sd over the repeats)

class attainment = share of that class's requests meeting the tier's SLO (failures = misses)

| U | tier | chat | rag | code |
|---|---|---|---|---|
| 400 | strict | 0.487 ± – | 0.380 ± – | 0.470 ± – |
| 400 | standard | 0.689 ± – | 0.807 ± – | 0.795 ± – |
| 400 | relaxed | 0.890 ± – | 0.889 ± – | 0.894 ± – |
| 520 | strict | 0.336 ± – | 0.363 ± – | 0.431 ± – |
| 520 | standard | 0.551 ± – | 0.704 ± – | 0.730 ± – |
| 520 | relaxed | 0.771 ± – | 0.939 ± – | 0.914 ± – |
| 800 | strict | 0.000 ± – | 0.000 ± – | 0.000 ± – |
| 800 | standard | 0.000 ± – | 0.000 ± – | 0.000 ± – |
| 800 | relaxed | 0.000 ± – | 0.000 ± – | 0.000 ± – |
| 1100 | strict | 0.000 ± – | 0.000 ± – | 0.000 ± – |
| 1100 | standard | 0.000 ± – | 0.000 ± – | 0.000 ± – |
| 1100 | relaxed | 0.000 ± – | 0.000 ± – | 0.000 ± – |

### Every repeat

| U | seed | strict | standard | relaxed | n | client lag p99 ms |
|---|---|---|---|---|---|---|
| 400 | 1 | 0.4598155467720685 | 0.7364953886693018 | 0.8906455862977603 | 759 | 18.52 |
| 520 | 1 | 0.36045197740112994 | 0.6169491525423729 | 0.8327683615819209 | 885 | 24.75 |
| 800 | 1 | 0.0 | 0.0 | 0.0 | 1153 | 34.11 |
| 1100 | 1 | 0.0 | 0.0 | 0.0 | 1171 | 35.31 |

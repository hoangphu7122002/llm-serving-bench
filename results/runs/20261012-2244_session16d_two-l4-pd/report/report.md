# GPU session 20261012-2244_session16d_two-l4-pd

Code: `18ee9a7`

## Steps

```
record ok 57 s
validate ok 3289 s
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
| 400 | strict | 1 | 0.321 ± – | 0.321 | 0.321 | fails (single run, no sd) |
| 400 | standard | 1 | 0.569 ± – | 0.569 | 0.569 | fails (single run, no sd) |
| 400 | relaxed | 1 | 0.779 ± – | 0.779 | 0.779 | fails (single run, no sd) |
| 520 | strict | 1 | 0.117 ± – | 0.117 | 0.117 | fails (single run, no sd) |
| 520 | standard | 1 | 0.243 ± – | 0.243 | 0.243 | fails (single run, no sd) |
| 520 | relaxed | 1 | 0.393 ± – | 0.393 | 0.393 | fails (single run, no sd) |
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
| 400 | strict | 0.338 ± – | 0.287 ± – | 0.311 ± – |
| 400 | standard | 0.525 ± – | 0.614 ± – | 0.649 ± – |
| 400 | relaxed | 0.737 ± – | 0.813 ± – | 0.865 ± – |
| 520 | strict | 0.109 ± – | 0.085 ± – | 0.173 ± – |
| 520 | standard | 0.196 ± – | 0.322 ± – | 0.306 ± – |
| 520 | relaxed | 0.316 ± – | 0.497 ± – | 0.520 ± – |
| 800 | strict | 0.000 ± – | 0.000 ± – | 0.000 ± – |
| 800 | standard | 0.000 ± – | 0.000 ± – | 0.000 ± – |
| 800 | relaxed | 0.000 ± – | 0.000 ± – | 0.000 ± – |
| 1100 | strict | 0.000 ± – | 0.000 ± – | 0.000 ± – |
| 1100 | standard | 0.000 ± – | 0.000 ± – | 0.000 ± – |
| 1100 | relaxed | 0.000 ± – | 0.000 ± – | 0.000 ± – |

### Every repeat

| U | seed | strict | standard | relaxed | n | client lag p99 ms |
|---|---|---|---|---|---|---|
| 400 | 1 | 0.32100396301188905 | 0.5693527080581242 | 0.7793923381770145 | 757 | 20.39 |
| 520 | 1 | 0.11657142857142858 | 0.24342857142857144 | 0.3931428571428571 | 875 | 27.47 |
| 800 | 1 | 0.0 | 0.0 | 0.0 | 995 | 30.03 |
| 1100 | 1 | 0.0 | 0.0 | 0.0 | 1077 | 31.36 |

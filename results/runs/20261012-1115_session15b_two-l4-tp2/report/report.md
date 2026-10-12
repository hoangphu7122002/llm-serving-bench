# GPU session 20261012-1115_session15b_two-l4-tp2

Code: `bbe441c`

## Steps

```
record ok 22 s
validate ok 2791 s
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
| 400 | strict | 1 | 0.606 ± – | 0.606 | 0.606 | fails (single run, no sd) |
| 400 | standard | 1 | 0.880 ± – | 0.880 | 0.880 | fails (single run, no sd) |
| 400 | relaxed | 1 | 0.929 ± – | 0.929 | 0.929 | holds (single run, no sd) |
| 520 | strict | 1 | 0.621 ± – | 0.621 | 0.621 | fails (single run, no sd) |
| 520 | standard | 1 | 0.872 ± – | 0.872 | 0.872 | fails (single run, no sd) |
| 520 | relaxed | 1 | 0.984 ± – | 0.984 | 0.984 | holds (single run, no sd) |
| 800 | strict | 1 | 0.284 ± – | 0.284 | 0.284 | fails (single run, no sd) |
| 800 | standard | 1 | 0.641 ± – | 0.641 | 0.641 | fails (single run, no sd) |
| 800 | relaxed | 1 | 0.881 ± – | 0.881 | 0.881 | fails (single run, no sd) |
| 1100 | strict | 1 | 0.000 ± – | 0.000 | 0.000 | fails (single run, no sd) |
| 1100 | standard | 1 | 0.000 ± – | 0.000 | 0.000 | fails (single run, no sd) |
| 1100 | relaxed | 1 | 0.000 ± – | 0.000 | 0.000 | fails (single run, no sd) |

### Capacity edge per tier

| tier | largest U that holds | next U (fails) |
|---|---|---|
| strict | – | 400 |
| standard | – | 400 |
| relaxed | 520 | 800 |

### Attainment per class (mean ± sd over the repeats)

class attainment = share of that class's requests meeting the tier's SLO (failures = misses)

| U | tier | chat | rag | code |
|---|---|---|---|---|
| 400 | strict | 0.652 ± – | 0.512 ± – | 0.577 ± – |
| 400 | standard | 0.868 ± – | 0.888 ± – | 0.906 ± – |
| 400 | relaxed | 0.939 ± – | 0.894 ± – | 0.940 ± – |
| 520 | strict | 0.650 ± – | 0.531 ± – | 0.623 ± – |
| 520 | standard | 0.837 ± – | 0.939 ± – | 0.909 ± – |
| 520 | relaxed | 0.974 ± – | 1.000 ± – | 1.000 ± – |
| 800 | strict | 0.278 ± – | 0.261 ± – | 0.327 ± – |
| 800 | standard | 0.558 ± – | 0.786 ± – | 0.739 ± – |
| 800 | relaxed | 0.814 ± – | 0.986 ± – | 0.973 ± – |
| 1100 | strict | 0.000 ± – | 0.000 ± – | 0.000 ± – |
| 1100 | standard | 0.000 ± – | 0.000 ± – | 0.000 ± – |
| 1100 | relaxed | 0.000 ± – | 0.000 ± – | 0.000 ± – |

### Every repeat

| U | seed | strict | standard | relaxed | n | client lag p99 ms |
|---|---|---|---|---|---|---|
| 400 | 1 | 0.6060606060606061 | 0.8801054018445322 | 0.9288537549407114 | 759 | 23.73 |
| 520 | 1 | 0.6209223847019123 | 0.8717660292463442 | 0.984251968503937 | 889 | 22.96 |
| 800 | 1 | 0.2837528604118993 | 0.6414950419527079 | 0.8810068649885584 | 1311 | 42.04 |
| 1100 | 1 | 0.0 | 0.0 | 0.0 | 1581 | 47.81 |

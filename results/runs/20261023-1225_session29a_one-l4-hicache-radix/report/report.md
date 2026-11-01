# GPU session 20261023-1225_session29a_one-l4-hicache-radix

Code: `bdc2c92`

## Steps

```
record ok 16 s
validate ok 3794 s
```

## Probe (F6): not run

## Quality (F7): not run

## Capacity (F8): not run

## Final configuration: 2 levels (U = 260..520), 1 repeats each (seeds 1), real think time

attainment = share of requests meeting the tier's SLO. A repeat = the same load with another seed (another request stream), so the spread over the repeats is the measurement noise. mean ± sd uses the sample sd (n − 1). **Capacity edge rule:** a tier's edge HOLDS at a level when mean − sd >= 0.90, else it FAILS (a single repeat has no sd: judged on the mean, marked).

status: ok

### Attainment per tier (mean ± sd over the repeats)

| U | tier | repeats | mean ± sd | reject rate | min | max | capacity edge |
|---|---|---|---|---|---|---|---|
| 260 | strict | 1 | 0.643 ± – | 0.000 ± – | 0.643 | 0.643 | fails (single run, no sd) |
| 260 | standard | 1 | 0.914 ± – | 0.000 ± – | 0.914 | 0.914 | holds (single run, no sd) |
| 260 | relaxed | 1 | 0.992 ± – | 0.000 ± – | 0.992 | 0.992 | holds (single run, no sd) |
| 520 | strict | 1 | 0.248 ± – | 0.000 ± – | 0.248 | 0.248 | fails (single run, no sd) |
| 520 | standard | 1 | 0.582 ± – | 0.000 ± – | 0.582 | 0.582 | fails (single run, no sd) |
| 520 | relaxed | 1 | 0.869 ± – | 0.000 ± – | 0.869 | 0.869 | fails (single run, no sd) |

reject rate = share of requests refused with 503 by admission control; they count as FAILED in the attainment (denominator = every request sent). The attainment of admitted requests alone is never a verdict.

### Capacity edge per tier

| tier | largest U that holds | next U (fails) |
|---|---|---|
| strict | – | 260 |
| standard | 260 | 520 |
| relaxed | 260 | 520 |

### Attainment per class (mean ± sd over the repeats)

class attainment = share of that class's requests meeting the tier's SLO (failures = misses)

| U | tier | chat | rag | code |
|---|---|---|---|---|
| 260 | strict | 0.690 ± – | 0.459 ± – | 0.650 ± – |
| 260 | standard | 0.897 ± – | 0.959 ± – | 0.950 ± – |
| 260 | relaxed | 0.989 ± – | 1.000 ± – | 1.000 ± – |
| 520 | strict | 0.228 ± – | 0.190 ± – | 0.451 ± – |
| 520 | standard | 0.564 ± – | 0.575 ± – | 0.696 ± – |
| 520 | relaxed | 0.825 ± – | 0.961 ± – | 0.980 ± – |

### Every repeat

| U | seed | strict | standard | relaxed | reject rate | prefix hit | n | client lag p99 ms |
|---|---|---|---|---|---|---|---|---|
| 260 | 1 | 0.6430379746835443 | 0.9139240506329114 | 0.9924050632911392 | 0.000 | 0.231 | 395 | 2.86 |
| 520 | 1 | 0.24849939975990396 | 0.5822328931572629 | 0.8691476590636255 | 0.000 | 0.160 | 833 | 4.4 |

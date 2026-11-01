# GPU session 20261023-1225_session29b_one-l4-hicache-64

Code: `bdc2c92`

## Steps

```
record ok 20 s
validate ok 3840 s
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
| 260 | strict | 1 | 0.720 ± – | 0.000 ± – | 0.720 | 0.720 | fails (single run, no sd) |
| 260 | standard | 1 | 0.927 ± – | 0.000 ± – | 0.927 | 0.927 | holds (single run, no sd) |
| 260 | relaxed | 1 | 0.992 ± – | 0.000 ± – | 0.992 | 0.992 | holds (single run, no sd) |
| 520 | strict | 1 | 0.359 ± – | 0.000 ± – | 0.359 | 0.359 | fails (single run, no sd) |
| 520 | standard | 1 | 0.770 ± – | 0.000 ± – | 0.770 | 0.770 | fails (single run, no sd) |
| 520 | relaxed | 1 | 0.951 ± – | 0.000 ± – | 0.951 | 0.951 | holds (single run, no sd) |

reject rate = share of requests refused with 503 by admission control; they count as FAILED in the attainment (denominator = every request sent). The attainment of admitted requests alone is never a verdict.

### Capacity edge per tier

| tier | largest U that holds | next U (fails) |
|---|---|---|
| strict | – | 260 |
| standard | 260 | 520 |
| relaxed | 520 | – |

### Attainment per class (mean ± sd over the repeats)

class attainment = share of that class's requests meeting the tier's SLO (failures = misses)

| U | tier | chat | rag | code |
|---|---|---|---|---|
| 260 | strict | 0.780 ± – | 0.432 ± – | 0.825 ± – |
| 260 | standard | 0.929 ± – | 0.905 ± – | 0.950 ± – |
| 260 | relaxed | 0.989 ± – | 1.000 ± – | 1.000 ± – |
| 520 | strict | 0.367 ± – | 0.288 ± – | 0.420 ± – |
| 520 | standard | 0.765 ± – | 0.758 ± – | 0.820 ± – |
| 520 | relaxed | 0.931 ± – | 0.993 ± – | 1.000 ± – |

### Every repeat

| U | seed | strict | standard | relaxed | reject rate | prefix hit | n | client lag p99 ms |
|---|---|---|---|---|---|---|---|---|
| 260 | 1 | 0.7196969696969697 | 0.9267676767676768 | 0.9924242424242424 | 0.000 | 0.346 | 396 | 3.32 |
| 520 | 1 | 0.3588516746411483 | 0.7703349282296651 | 0.9509569377990431 | 0.000 | 0.292 | 836 | 22.07 |

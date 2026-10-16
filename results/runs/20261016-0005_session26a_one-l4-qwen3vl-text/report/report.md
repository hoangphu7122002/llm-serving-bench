# GPU session 20261016-0005_session26a_one-l4-qwen3vl-text

Code: `6365cd3`

## Steps

```
record ok 27 s
validate ok 2022 s
```

## Probe (F6): not run

## Quality (F7): not run

## Capacity (F8): not run

## Final configuration: 1 levels (U = 225..225), 3 repeats each (seeds 1, 2, 3), real think time

attainment = share of requests meeting the tier's SLO. A repeat = the same load with another seed (another request stream), so the spread over the repeats is the measurement noise. mean ± sd uses the sample sd (n − 1). **Capacity edge rule:** a tier's edge HOLDS at a level when mean − sd >= 0.90, else it FAILS (a single repeat has no sd: judged on the mean, marked).

status: ok

### Attainment per tier (mean ± sd over the repeats)

| U | tier | repeats | mean ± sd | reject rate | min | max | capacity edge |
|---|---|---|---|---|---|---|---|
| 225 | strict | 3 | 0.370 ± 0.055 | 0.000 ± 0.000 | 0.312 | 0.421 | fails |
| 225 | standard | 3 | 0.664 ± 0.069 | 0.000 ± 0.000 | 0.605 | 0.740 | fails |
| 225 | relaxed | 3 | 0.916 ± 0.022 | 0.000 ± 0.000 | 0.890 | 0.932 | fails |

reject rate = share of requests refused with 503 by admission control; they count as FAILED in the attainment (denominator = every request sent). The attainment of admitted requests alone is never a verdict.

### Capacity edge per tier

| tier | largest U that holds | next U (fails) |
|---|---|---|
| strict | – | 225 |
| standard | – | 225 |
| relaxed | – | 225 |

### Attainment per class (mean ± sd over the repeats)

class attainment = share of that class's requests meeting the tier's SLO (failures = misses)

| U | tier | chat | rag | code |
|---|---|---|---|---|
| 225 | strict | 0.435 ± 0.041 | 0.197 ± 0.042 | 0.403 ± 0.111 |
| 225 | standard | 0.705 ± 0.072 | 0.572 ± 0.087 | 0.662 ± 0.055 |
| 225 | relaxed | 0.874 ± 0.042 | 0.968 ± 0.003 | 0.965 ± 0.003 |

### Every repeat

| U | seed | strict | standard | relaxed | reject rate | n | client lag p99 ms |
|---|---|---|---|---|---|---|---|
| 225 | 1 | 0.3119047619047619 | 0.6047619047619047 | 0.8904761904761904 | 0.000 | 420 | 4.39 |
| 225 | 2 | 0.3770053475935829 | 0.6470588235294118 | 0.9251336898395722 | 0.000 | 374 | 3.03 |
| 225 | 3 | 0.42105263157894735 | 0.739938080495356 | 0.9318885448916409 | 0.000 | 323 | 3.0 |

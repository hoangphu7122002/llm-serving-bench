# GPU session 20261014-1621-18j_session18j_four-l4-length-t4k

Code: `ae1cd0c`

## Steps

```
record ok 21 s
validate ok 837 s
```

## Probe (F6): not run

## Quality (F7): not run

## Capacity (F8): not run

## Final configuration: 1 levels (U = 1500..1500), 1 repeats each (seeds 1), real think time

attainment = share of requests meeting the tier's SLO. A repeat = the same load with another seed (another request stream), so the spread over the repeats is the measurement noise. mean ± sd uses the sample sd (n − 1). **Capacity edge rule:** a tier's edge HOLDS at a level when mean − sd >= 0.90, else it FAILS (a single repeat has no sd: judged on the mean, marked).

status: ok

### Attainment per tier (mean ± sd over the repeats)

| U | tier | repeats | mean ± sd | reject rate | min | max | capacity edge |
|---|---|---|---|---|---|---|---|
| 1500 | strict | 1 | 0.361 ± – | 0.000 ± – | 0.361 | 0.361 | fails (single run, no sd) |
| 1500 | standard | 1 | 0.845 ± – | 0.000 ± – | 0.845 | 0.845 | fails (single run, no sd) |
| 1500 | relaxed | 1 | 0.946 ± – | 0.000 ± – | 0.946 | 0.946 | holds (single run, no sd) |

reject rate = share of requests refused with 503 by admission control; they count as FAILED in the attainment (denominator = every request sent). The attainment of admitted requests alone is never a verdict.

### Capacity edge per tier

| tier | largest U that holds | next U (fails) |
|---|---|---|
| strict | – | 1500 |
| standard | – | 1500 |
| relaxed | 1500 | – |

### Attainment per class (mean ± sd over the repeats)

class attainment = share of that class's requests meeting the tier's SLO (failures = misses)

| U | tier | chat | rag | code |
|---|---|---|---|---|
| 1500 | strict | 0.357 ± – | 0.308 ± – | 0.440 ± – |
| 1500 | standard | 0.831 ± – | 0.853 ± – | 0.881 ± – |
| 1500 | relaxed | 0.942 ± – | 0.949 ± – | 0.954 ± – |

### Every repeat

| U | seed | strict | standard | relaxed | reject rate | n | client lag p99 ms |
|---|---|---|---|---|---|---|---|
| 1500 | 1 | 0.36087824351297404 | 0.8451097804391218 | 0.9457085828343313 | 0.000 | 2505 | 15.72 |

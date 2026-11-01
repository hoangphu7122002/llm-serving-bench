# GPU session 20261024-1930_session33b_one-l4-vllm-offload-hi-64

## Steps

```
validate ok 2244 s
```

## Probe (F6): not run

## Quality (F7): not run

## Capacity (F8): not run

## Final configuration: 1 levels (U = 520..520), 1 repeats each (seeds 1), real think time

attainment = share of requests meeting the tier's SLO. A repeat = the same load with another seed (another request stream), so the spread over the repeats is the measurement noise. mean ± sd uses the sample sd (n − 1). **Capacity edge rule:** a tier's edge HOLDS at a level when mean − sd >= 0.90, else it FAILS (a single repeat has no sd: judged on the mean, marked).

status: ok

### Attainment per tier (mean ± sd over the repeats)

| U | tier | repeats | mean ± sd | reject rate | min | max | capacity edge |
|---|---|---|---|---|---|---|---|
| 520 | strict | 1 | 0.304 ± – | 0.000 ± – | 0.304 | 0.304 | fails (single run, no sd) |
| 520 | standard | 1 | 0.799 ± – | 0.000 ± – | 0.799 | 0.799 | fails (single run, no sd) |
| 520 | relaxed | 1 | 0.954 ± – | 0.000 ± – | 0.954 | 0.954 | holds (single run, no sd) |

reject rate = share of requests refused with 503 by admission control; they count as FAILED in the attainment (denominator = every request sent). The attainment of admitted requests alone is never a verdict.

### Capacity edge per tier

| tier | largest U that holds | next U (fails) |
|---|---|---|
| strict | – | 520 |
| standard | – | 520 |
| relaxed | 520 | – |

### Attainment per class (mean ± sd over the repeats)

class attainment = share of that class's requests meeting the tier's SLO (failures = misses)

| U | tier | chat | rag | code |
|---|---|---|---|---|
| 520 | strict | 0.297 ± – | 0.234 ± – | 0.451 ± – |
| 520 | standard | 0.777 ± – | 0.831 ± – | 0.873 ± – |
| 520 | relaxed | 0.934 ± – | 1.000 ± – | 1.000 ± – |

### Every repeat

| U | seed | strict | standard | relaxed | reject rate | prefix hit | n | client lag p99 ms |
|---|---|---|---|---|---|---|---|---|
| 520 | 1 | 0.30419161676646705 | 0.7988023952095809 | 0.9544910179640719 | 0.000 | 0.289 | 835 | 25.08 |

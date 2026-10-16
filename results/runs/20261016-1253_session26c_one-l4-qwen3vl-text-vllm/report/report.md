# GPU session 20261016-1253_session26c_one-l4-qwen3vl-text-vllm

Code: `e7bcb8c`

## Steps

```
record ok 22 s
validate ok 977 s
```

## Probe (F6): not run

## Quality (F7): not run

## Capacity (F8): not run

## Final configuration: 1 levels (U = 225..225), 1 repeats each (seeds 1), real think time

attainment = share of requests meeting the tier's SLO. A repeat = the same load with another seed (another request stream), so the spread over the repeats is the measurement noise. mean ± sd uses the sample sd (n − 1). **Capacity edge rule:** a tier's edge HOLDS at a level when mean − sd >= 0.90, else it FAILS (a single repeat has no sd: judged on the mean, marked).

status: ok

### Attainment per tier (mean ± sd over the repeats)

| U | tier | repeats | mean ± sd | reject rate | min | max | capacity edge |
|---|---|---|---|---|---|---|---|
| 225 | strict | 1 | 0.641 ± – | 0.000 ± – | 0.641 | 0.641 | fails (single run, no sd) |
| 225 | standard | 1 | 0.888 ± – | 0.000 ± – | 0.888 | 0.888 | fails (single run, no sd) |
| 225 | relaxed | 1 | 0.974 ± – | 0.000 ± – | 0.974 | 0.974 | holds (single run, no sd) |

reject rate = share of requests refused with 503 by admission control; they count as FAILED in the attainment (denominator = every request sent). The attainment of admitted requests alone is never a verdict.

### Capacity edge per tier

| tier | largest U that holds | next U (fails) |
|---|---|---|
| strict | – | 225 |
| standard | – | 225 |
| relaxed | 225 | – |

### Attainment per class (mean ± sd over the repeats)

class attainment = share of that class's requests meeting the tier's SLO (failures = misses)

| U | tier | chat | rag | code |
|---|---|---|---|---|
| 225 | strict | 0.710 ± – | 0.552 ± – | 0.580 ± – |
| 225 | standard | 0.866 ± – | 0.897 ± – | 0.938 ± – |
| 225 | relaxed | 0.955 ± – | 1.000 ± – | 0.988 ± – |

### Every repeat

| U | seed | strict | standard | relaxed | reject rate | n | client lag p99 ms |
|---|---|---|---|---|---|---|---|
| 225 | 1 | 0.6413301662707839 | 0.8883610451306413 | 0.9738717339667459 | 0.000 | 421 | 10.31 |

# GPU session 20261030-1130_session34a_trtllm-l4-b2048

Code: `a912093`

## Steps

```
record ok 65 s
smoke ok 237 s
validate ok 2002 s
```

## Probe (F6): not run

## Quality (F7): not run

## Capacity (F8): not run

## Final configuration: 3 levels (U = 150..300), 1 repeats each (seeds 1), real think time

attainment = share of requests meeting the tier's SLO. A repeat = the same load with another seed (another request stream), so the spread over the repeats is the measurement noise. mean ± sd uses the sample sd (n − 1). **Capacity edge rule:** a tier's edge HOLDS at a level when mean − sd >= 0.90, else it FAILS (a single repeat has no sd: judged on the mean, marked).

status: ok

### Attainment per tier (mean ± sd over the repeats)

| U | tier | repeats | mean ± sd | reject rate | min | max | capacity edge |
|---|---|---|---|---|---|---|---|
| 150 | strict | 1 | 0.583 ± – | 0.000 ± – | 0.583 | 0.583 | fails (single run, no sd) |
| 150 | standard | 1 | 0.767 ± – | 0.000 ± – | 0.767 | 0.767 | fails (single run, no sd) |
| 150 | relaxed | 1 | 0.927 ± – | 0.000 ± – | 0.927 | 0.927 | holds (single run, no sd) |
| 225 | strict | 1 | 0.511 ± – | 0.000 ± – | 0.511 | 0.511 | fails (single run, no sd) |
| 225 | standard | 1 | 0.772 ± – | 0.000 ± – | 0.772 | 0.772 | fails (single run, no sd) |
| 225 | relaxed | 1 | 0.935 ± – | 0.000 ± – | 0.935 | 0.935 | holds (single run, no sd) |
| 300 | strict | 1 | 0.432 ± – | 0.000 ± – | 0.432 | 0.432 | fails (single run, no sd) |
| 300 | standard | 1 | 0.788 ± – | 0.000 ± – | 0.788 | 0.788 | fails (single run, no sd) |
| 300 | relaxed | 1 | 0.949 ± – | 0.000 ± – | 0.949 | 0.949 | holds (single run, no sd) |

reject rate = share of requests refused with 503 by admission control; they count as FAILED in the attainment (denominator = every request sent). The attainment of admitted requests alone is never a verdict.

### Capacity edge per tier

| tier | largest U that holds | next U (fails) |
|---|---|---|
| strict | – | 150 |
| standard | – | 150 |
| relaxed | 300 | – |

### Attainment per class (mean ± sd over the repeats)

class attainment = share of that class's requests meeting the tier's SLO (failures = misses)

| U | tier | chat | rag | code |
|---|---|---|---|---|
| 150 | strict | 0.623 ± – | 0.528 ± – | 0.531 ± – |
| 150 | standard | 0.832 ± – | 0.639 ± – | 0.735 ± – |
| 150 | relaxed | 0.964 ± – | 0.819 ± – | 0.959 ± – |
| 225 | strict | 0.498 ± – | 0.509 ± – | 0.550 ± – |
| 225 | standard | 0.789 ± – | 0.737 ± – | 0.775 ± – |
| 225 | relaxed | 0.973 ± – | 0.886 ± – | 0.900 ± – |
| 300 | strict | 0.424 ± – | 0.424 ± – | 0.469 ± – |
| 300 | standard | 0.817 ± – | 0.773 ± – | 0.714 ± – |
| 300 | relaxed | 0.975 ± – | 0.962 ± – | 0.847 ± – |

### Every repeat

| U | seed | strict | standard | relaxed | reject rate | prefix hit | n | client lag p99 ms |
|---|---|---|---|---|---|---|---|---|
| 150 | 1 | 0.5833333333333334 | 0.7673611111111112 | 0.9270833333333334 | 0.000 | 0.128 | 288 | 2.91 |
| 225 | 1 | 0.5107913669064749 | 0.7721822541966427 | 0.935251798561151 | 0.000 | 0.069 | 417 | 3.09 |
| 300 | 1 | 0.4321880650994575 | 0.7884267631103075 | 0.9493670886075949 | 0.000 | 0.131 | 553 | 6.21 |

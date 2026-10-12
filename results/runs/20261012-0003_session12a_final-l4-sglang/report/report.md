# GPU session 20261012-0003_session12a_final-l4-sglang

## Steps

```
validate ok 4038 s
```

## Probe (F6): not run

## Quality (F7): not run

## Capacity (F8): not run

## Final configuration: 2 levels (U = 260..560), 3 repeats each (seeds 1, 2, 3), real think time

attainment = share of requests meeting the tier's SLO. A repeat = the same load with another seed (another request stream), so the spread over the repeats is the measurement noise. mean ± sd uses the sample sd (n − 1). **Capacity edge rule:** a tier's edge HOLDS at a level when mean − sd >= 0.90, else it FAILS (a single repeat has no sd: judged on the mean, marked).

status: ok

### Attainment per tier (mean ± sd over the repeats)

| U | tier | repeats | mean ± sd | min | max | capacity edge |
|---|---|---|---|---|---|---|
| 260 | strict | 3 | 0.599 ± 0.009 | 0.588 | 0.605 | fails |
| 260 | standard | 3 | 0.886 ± 0.021 | 0.861 | 0.898 | fails |
| 260 | relaxed | 3 | 0.973 ± 0.020 | 0.951 | 0.989 | holds |
| 560 | strict | 3 | 0.186 ± 0.056 | 0.138 | 0.247 | fails |
| 560 | standard | 3 | 0.506 ± 0.149 | 0.398 | 0.676 | fails |
| 560 | relaxed | 3 | 0.804 ± 0.125 | 0.706 | 0.944 | fails |

### Capacity edge per tier

| tier | largest U that holds | next U (fails) |
|---|---|---|
| strict | – | 260 |
| standard | – | 260 |
| relaxed | 260 | 560 |

### Attainment per class (mean ± sd over the repeats)

class attainment = share of that class's requests meeting the tier's SLO (failures = misses)

| U | tier | chat | rag | code |
|---|---|---|---|---|
| 260 | strict | 0.642 ± 0.012 | 0.463 ± 0.017 | 0.618 ± 0.067 |
| 260 | standard | 0.869 ± 0.019 | 0.906 ± 0.056 | 0.914 ± 0.038 |
| 260 | relaxed | 0.970 ± 0.017 | 0.974 ± 0.035 | 0.980 ± 0.010 |
| 560 | strict | 0.185 ± 0.057 | 0.125 ± 0.030 | 0.266 ± 0.093 |
| 560 | standard | 0.494 ± 0.148 | 0.493 ± 0.163 | 0.564 ± 0.152 |
| 560 | relaxed | 0.750 ± 0.148 | 0.888 ± 0.090 | 0.884 ± 0.116 |

### Every repeat

| U | seed | strict | standard | relaxed | n | client lag p99 ms |
|---|---|---|---|---|---|---|
| 260 | 1 | 0.6053130929791272 | 0.8614800759013282 | 0.9506641366223909 | 527 | 15.25 |
| 260 | 2 | 0.6043010752688172 | 0.896774193548387 | 0.989247311827957 | 465 | 6.51 |
| 260 | 3 | 0.5883777239709443 | 0.8983050847457628 | 0.9782082324455206 | 413 | 2.3 |
| 560 | 1 | 0.13779128672745694 | 0.3981762917933131 | 0.7061803444782169 | 987 | 35.06 |
| 560 | 2 | 0.17305801376597837 | 0.44346116027531957 | 0.7620452310717798 | 1017 | 29.43 |
| 560 | 3 | 0.2471655328798186 | 0.6757369614512472 | 0.9444444444444444 | 882 | 19.43 |

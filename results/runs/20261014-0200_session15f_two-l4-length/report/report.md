# GPU session 20261014-0200_session15f_two-l4-length

Code: `400cf0d`

## Steps

```
record ok 18 s
validate ok 3947 s
```

## Probe (F6): not run

## Quality (F7): not run

## Capacity (F8): not run

## Final configuration: 2 levels (U = 640..800), 3 repeats each (seeds 1, 2, 3), real think time

attainment = share of requests meeting the tier's SLO. A repeat = the same load with another seed (another request stream), so the spread over the repeats is the measurement noise. mean ± sd uses the sample sd (n − 1). **Capacity edge rule:** a tier's edge HOLDS at a level when mean − sd >= 0.90, else it FAILS (a single repeat has no sd: judged on the mean, marked).

status: ok

### Attainment per tier (mean ± sd over the repeats)

| U | tier | repeats | mean ± sd | min | max | capacity edge |
|---|---|---|---|---|---|---|
| 640 | strict | 3 | 0.632 ± 0.056 | 0.577 | 0.690 | fails |
| 640 | standard | 3 | 0.931 ± 0.014 | 0.915 | 0.942 | holds |
| 640 | relaxed | 3 | 0.991 ± 0.006 | 0.985 | 0.995 | holds |
| 800 | strict | 3 | 0.546 ± 0.050 | 0.500 | 0.600 | fails |
| 800 | standard | 3 | 0.894 ± 0.009 | 0.884 | 0.903 | fails |
| 800 | relaxed | 3 | 0.981 ± 0.006 | 0.976 | 0.987 | holds |

### Capacity edge per tier

| tier | largest U that holds | next U (fails) |
|---|---|---|
| strict | – | 640 |
| standard | 640 | 800 |
| relaxed | 800 | – |

### Attainment per class (mean ± sd over the repeats)

class attainment = share of that class's requests meeting the tier's SLO (failures = misses)

| U | tier | chat | rag | code |
|---|---|---|---|---|
| 640 | strict | 0.679 ± 0.076 | 0.475 ± 0.031 | 0.662 ± 0.061 |
| 640 | standard | 0.935 ± 0.014 | 0.911 ± 0.011 | 0.937 ± 0.016 |
| 640 | relaxed | 0.988 ± 0.008 | 0.994 ± 0.007 | 0.996 ± 0.003 |
| 800 | strict | 0.597 ± 0.077 | 0.379 ± 0.017 | 0.558 ± 0.019 |
| 800 | standard | 0.909 ± 0.008 | 0.835 ± 0.042 | 0.910 ± 0.036 |
| 800 | relaxed | 0.977 ± 0.007 | 0.984 ± 0.010 | 0.989 ± 0.006 |

### Every repeat

| U | seed | strict | standard | relaxed | n | client lag p99 ms |
|---|---|---|---|---|---|---|
| 640 | 1 | 0.6298763082778306 | 0.9153187440532826 | 0.9847764034253093 | 1051 | 12.49 |
| 640 | 2 | 0.5772727272727273 | 0.9345454545454546 | 0.9936363636363637 | 1100 | 12.03 |
| 640 | 3 | 0.6895551257253385 | 0.941972920696325 | 0.995164410058027 | 1034 | 9.99 |
| 800 | 1 | 0.539453717754173 | 0.8952959028831563 | 0.9795144157814871 | 1318 | 15.62 |
| 800 | 2 | 0.5 | 0.9028189910979229 | 0.9866468842729971 | 1348 | 15.27 |
| 800 | 3 | 0.5998421468034728 | 0.8839779005524862 | 0.9755327545382794 | 1267 | 16.17 |

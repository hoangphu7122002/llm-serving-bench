# GPU session 20261012-1115_session15c_two-l4-length

Code: `bbe441c`

## Steps

```
record ok 28 s
validate ok 2746 s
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
| 400 | strict | 1 | 0.722 ± – | 0.722 | 0.722 | fails (single run, no sd) |
| 400 | standard | 1 | 0.916 ± – | 0.916 | 0.916 | holds (single run, no sd) |
| 400 | relaxed | 1 | 0.946 ± – | 0.946 | 0.946 | holds (single run, no sd) |
| 520 | strict | 1 | 0.724 ± – | 0.724 | 0.724 | fails (single run, no sd) |
| 520 | standard | 1 | 0.951 ± – | 0.951 | 0.951 | holds (single run, no sd) |
| 520 | relaxed | 1 | 0.994 ± – | 0.994 | 0.994 | holds (single run, no sd) |
| 800 | strict | 1 | 0.502 ± – | 0.502 | 0.502 | fails (single run, no sd) |
| 800 | standard | 1 | 0.882 ± – | 0.882 | 0.882 | fails (single run, no sd) |
| 800 | relaxed | 1 | 0.977 ± – | 0.977 | 0.977 | holds (single run, no sd) |
| 1100 | strict | 1 | 0.257 ± – | 0.257 | 0.257 | fails (single run, no sd) |
| 1100 | standard | 1 | 0.709 ± – | 0.709 | 0.709 | fails (single run, no sd) |
| 1100 | relaxed | 1 | 0.844 ± – | 0.844 | 0.844 | fails (single run, no sd) |

### Capacity edge per tier

| tier | largest U that holds | next U (fails) |
|---|---|---|
| strict | – | 400 |
| standard | 520 | 800 |
| relaxed | 800 | 1100 |

### Attainment per class (mean ± sd over the repeats)

class attainment = share of that class's requests meeting the tier's SLO (failures = misses)

| U | tier | chat | rag | code |
|---|---|---|---|---|
| 400 | strict | 0.784 ± – | 0.614 ± – | 0.664 ± – |
| 400 | standard | 0.925 ± – | 0.889 ± – | 0.919 ± – |
| 400 | relaxed | 0.952 ± – | 0.924 ± – | 0.953 ± – |
| 520 | strict | 0.779 ± – | 0.603 ± – | 0.680 ± – |
| 520 | standard | 0.942 ± – | 0.944 ± – | 0.983 ± – |
| 520 | relaxed | 0.991 ± – | 1.000 ± – | 1.000 ± – |
| 800 | strict | 0.531 ± – | 0.384 ± – | 0.543 ± – |
| 800 | standard | 0.884 ± – | 0.862 ± – | 0.895 ± – |
| 800 | relaxed | 0.969 ± – | 0.989 ± – | 0.988 ± – |
| 1100 | strict | 0.260 ± – | 0.178 ± – | 0.344 ± – |
| 1100 | standard | 0.777 ± – | 0.559 ± – | 0.677 ± – |
| 1100 | relaxed | 0.890 ± – | 0.763 ± – | 0.798 ± – |

### Every repeat

| U | seed | strict | standard | relaxed | n | client lag p99 ms |
|---|---|---|---|---|---|---|
| 400 | 1 | 0.7223684210526315 | 0.9157894736842105 | 0.9460526315789474 | 760 | 16.15 |
| 520 | 1 | 0.7244094488188977 | 0.9505061867266592 | 0.9943757030371203 | 889 | 19.04 |
| 800 | 1 | 0.5022761760242792 | 0.881638846737481 | 0.9772382397572079 | 1318 | 43.64 |
| 1100 | 1 | 0.2573932092004381 | 0.7092004381161008 | 0.8444687842278203 | 1826 | 58.83 |

WARNING: client lag p99 = 59 ms (max 552 ms) at U = 1100: the load generator may be the bottleneck, TTFT / TPOT include client delay

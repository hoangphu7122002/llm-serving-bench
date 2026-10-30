# GPU session 20261030-1420_session34c_trtllm-l4-b2048

Code: `a912093`

## Steps

```
record ok 56 s
smoke ok 229 s
validate ok 1998 s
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
| 150 | strict | 1 | 0.557 ± – | 0.000 ± – | 0.557 | 0.557 | fails (single run, no sd) |
| 150 | standard | 1 | 0.768 ± – | 0.000 ± – | 0.768 | 0.768 | fails (single run, no sd) |
| 150 | relaxed | 1 | 0.917 ± – | 0.000 ± – | 0.917 | 0.917 | holds (single run, no sd) |
| 225 | strict | 1 | 0.528 ± – | 0.000 ± – | 0.528 | 0.528 | fails (single run, no sd) |
| 225 | standard | 1 | 0.789 ± – | 0.000 ± – | 0.789 | 0.789 | fails (single run, no sd) |
| 225 | relaxed | 1 | 0.933 ± – | 0.000 ± – | 0.933 | 0.933 | holds (single run, no sd) |
| 300 | strict | 1 | 0.420 ± – | 0.000 ± – | 0.420 | 0.420 | fails (single run, no sd) |
| 300 | standard | 1 | 0.776 ± – | 0.000 ± – | 0.776 | 0.776 | fails (single run, no sd) |
| 300 | relaxed | 1 | 0.948 ± – | 0.000 ± – | 0.948 | 0.948 | holds (single run, no sd) |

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
| 150 | strict | 0.619 ± – | 0.444 ± – | 0.510 ± – |
| 150 | standard | 0.821 ± – | 0.653 ± – | 0.755 ± – |
| 150 | relaxed | 0.958 ± – | 0.806 ± – | 0.939 ± – |
| 225 | strict | 0.529 ± – | 0.500 ± – | 0.562 ± – |
| 225 | standard | 0.803 ± – | 0.746 ± – | 0.812 ± – |
| 225 | relaxed | 0.964 ± – | 0.895 ± – | 0.900 ± – |
| 300 | strict | 0.396 ± – | 0.424 ± – | 0.490 ± – |
| 300 | standard | 0.793 ± – | 0.758 ± – | 0.745 ± – |
| 300 | relaxed | 0.972 ± – | 0.939 ± – | 0.878 ± – |

### Every repeat

| U | seed | strict | standard | relaxed | reject rate | prefix hit | n | client lag p99 ms |
|---|---|---|---|---|---|---|---|---|
| 150 | 1 | 0.5570934256055363 | 0.7681660899653979 | 0.916955017301038 | 0.000 | 0.129 | 289 | 2.91 |
| 225 | 1 | 0.5275779376498801 | 0.7889688249400479 | 0.9328537170263789 | 0.000 | 0.069 | 417 | 3.15 |
| 300 | 1 | 0.41952983725135623 | 0.7757685352622061 | 0.9475587703435805 | 0.000 | 0.131 | 553 | 9.28 |

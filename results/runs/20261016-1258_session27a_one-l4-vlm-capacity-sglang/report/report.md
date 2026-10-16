# GPU session 20261016-1258_session27a_one-l4-vlm-capacity-sglang

Code: `b343464`

## Steps

```
record ok 21 s
validate ok 3295 s
```

## Probe (F6): not run

## Quality (F7): not run

## Capacity (F8): not run

## Capacity search: 5 levels (U = 50..400), real think time

attainment = share of requests meeting the tier's SLO (pass ≥ 0.90)

reject rate = share of requests refused with 503 by admission control; they count as FAILED in the attainment (denominator = every request sent). The attainment of admitted requests alone is never a verdict.

| U | strict | standard | relaxed | reject rate | n | client lag p99 ms | source |
|---|---|---|---|---|---|---|---|
| 50 | 0.9891304347826086 | 0.9891304347826086 | 1.0 | 0.000 | 92 | 3.78 | measured |
| 100 | 0.9435897435897436 | 0.9897435897435898 | 1.0 | 0.000 | 195 | 36.89 | measured |
| 200 | 0.32989690721649484 | 0.9948453608247423 | 1.0 | 0.000 | 388 | 55.32 | measured |
| 300 | 0.06153846153846154 | 0.9961538461538462 | 0.9980769230769231 | 0.000 | 520 | 59.93 | measured |
| 400 | 0.005657708628005658 | 0.6478076379066479 | 0.9957567185289957 | 0.000 | 707 | 61.36 | measured |

status: ok-partial — search stopped early (deadline: 7 min left, a level needs ~13); the bracket is the last word

| tier | capacity (max U) | pass | fail | note |
|---|---|---|---|---|
| standard | – | 300 | 400 | NOT finished (stopped) |

WARNING: client lag p99 = 55 ms (max 130 ms) at U = 200: the load generator may be the bottleneck, TTFT / TPOT include client delay

WARNING: client lag p99 = 60 ms (max 124 ms) at U = 300: the load generator may be the bottleneck, TTFT / TPOT include client delay

WARNING: client lag p99 = 61 ms (max 140 ms) at U = 400: the load generator may be the bottleneck, TTFT / TPOT include client delay

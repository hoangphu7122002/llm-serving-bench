# GPU session 20261016-1258_session27b_one-l4-vlm-capacity-vllm

Code: `b343464`

## Steps

```
record ok 21 s
validate ok 3500 s
```

## Probe (F6): not run

## Quality (F7): not run

## Capacity (F8): not run

## Capacity search: 5 levels (U = 50..400), real think time

attainment = share of requests meeting the tier's SLO (pass ≥ 0.90)

reject rate = share of requests refused with 503 by admission control; they count as FAILED in the attainment (denominator = every request sent). The attainment of admitted requests alone is never a verdict.

| U | strict | standard | relaxed | reject rate | n | client lag p99 ms | source |
|---|---|---|---|---|---|---|---|
| 50 | 1.0 | 1.0 | 1.0 | 0.000 | 91 | 4.39 | measured |
| 100 | 0.9025641025641026 | 1.0 | 1.0 | 0.000 | 195 | 35.63 | measured |
| 200 | 0.2345360824742268 | 1.0 | 1.0 | 0.000 | 388 | 54.97 | measured |
| 300 | 0.04230769230769231 | 1.0 | 1.0 | 0.000 | 520 | 60.0 | measured |
| 400 | 0.005657708628005658 | 0.7185289957567186 | 0.9985855728429985 | 0.000 | 707 | 63.34 | measured |

status: ok-partial — search stopped early (deadline: 3 min left, a level needs ~13); the bracket is the last word

| tier | capacity (max U) | pass | fail | note |
|---|---|---|---|---|
| standard | – | 300 | 400 | NOT finished (stopped) |

WARNING: client lag p99 = 55 ms (max 129 ms) at U = 200: the load generator may be the bottleneck, TTFT / TPOT include client delay

WARNING: client lag p99 = 60 ms (max 124 ms) at U = 300: the load generator may be the bottleneck, TTFT / TPOT include client delay

WARNING: client lag p99 = 63 ms (max 148 ms) at U = 400: the load generator may be the bottleneck, TTFT / TPOT include client delay

# GPU session 20261014-1442_session18h_four-l4-length-2x2

Code: `c3fa090`

## Steps

```
record ok 22 s
validate ok 2139 s
```

## Probe (F6): not run

## Quality (F7): not run

## Capacity (F8): not run

## Capacity search: 4 levels (U = 1200..2400), real think time

attainment = share of requests meeting the tier's SLO (pass ≥ 0.90)

reject rate = share of requests refused with 503 by admission control; they count as FAILED in the attainment (denominator = every request sent). The attainment of admitted requests alone is never a verdict.

| U | strict | standard | relaxed | reject rate | n | client lag p99 ms | source |
|---|---|---|---|---|---|---|---|
| 1200 | 0.668 | 0.925 | 0.97 | – | – | – | reused (earlier run) |
| 1500 | 0.5142748382185002 | 0.8382185001903312 | 0.924628854206319 | 0.000 | 2627 | 14.32 | measured |
| 1800 | 0.4063809216886884 | 0.8443441830486625 | 0.9297454076699968 | 0.000 | 3103 | 16.11 | measured |
| 2400 | 0.19081532416502947 | 0.6362966601178782 | 0.7868369351669942 | 0.000 | 4072 | 30.42 | measured |

status: ok

| tier | capacity (max U) | pass | fail | note |
|---|---|---|---|---|
| standard | 1200 | 1200 | 1500 | searched |

reused from an earlier run (not measured here): U = 1200

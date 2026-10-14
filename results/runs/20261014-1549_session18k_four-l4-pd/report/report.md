# GPU session 20261014-1549-18k_session18k_four-l4-pd

Code: `cd235ef`

## Steps

```
record ok 22 s
validate ok 1570 s
```

## Probe (F6): not run

## Quality (F7): not run

## Capacity (F8): not run

## Capacity search: 2 levels (U = 1..1500), real think time

attainment = share of requests meeting the tier's SLO (pass ≥ 0.90)

reject rate = share of requests refused with 503 by admission control; they count as FAILED in the attainment (denominator = every request sent). The attainment of admitted requests alone is never a verdict.

| U | strict | standard | relaxed | reject rate | n | client lag p99 ms | source |
|---|---|---|---|---|---|---|---|
| 1 | 0.0 | 0.0 | 0.0 | 0.000 | 0 | 2.78 | measured |
| 1500 | 0.0 | 0.0 | 0.0011411182959300114 | 0.000 | 2629 | 21.79 | measured |

status: ok

| tier | capacity (max U) | pass | fail | note |
|---|---|---|---|---|
| standard | 0 | – | 1 | searched |

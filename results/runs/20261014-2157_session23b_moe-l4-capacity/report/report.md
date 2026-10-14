# GPU session 20261014-2157_session23b_moe-l4-capacity

Code: `17e137f`

## Steps

```
record ok 20 s
validate ok 1542 s
```

## Probe (F6): not run

## Quality (F7): not run

## Capacity (F8): not run

## Capacity search: 2 levels (U = 1..160), real think time

attainment = share of requests meeting the tier's SLO (pass ≥ 0.90)

reject rate = share of requests refused with 503 by admission control; they count as FAILED in the attainment (denominator = every request sent). The attainment of admitted requests alone is never a verdict.

| U | strict | standard | relaxed | reject rate | n | client lag p99 ms | source |
|---|---|---|---|---|---|---|---|
| 1 | 0.0 | 0.0 | 0.0 | 0.000 | 0 | 1.24 | measured |
| 160 | 0.4206896551724138 | 0.6689655172413793 | 0.8896551724137931 | 0.000 | 290 | 2.79 | measured |

status: ok

| tier | capacity (max U) | pass | fail | note |
|---|---|---|---|---|
| standard | 0 | – | 1 | searched |

# GPU session 20261014-1420_session18g_four-l4-length-2x2

Code: `c3fa090`

## Steps

```
record ok 22 s
validate ok 825 s
```

## Probe (F6): not run

## Quality (F7): not run

## Capacity (F8): not run

## Capacity search: 1 levels (U = 1200..1200), real think time

attainment = share of requests meeting the tier's SLO (pass ≥ 0.90)

reject rate = share of requests refused with 503 by admission control; they count as FAILED in the attainment (denominator = every request sent). The attainment of admitted requests alone is never a verdict.

| U | strict | standard | relaxed | reject rate | n | client lag p99 ms | source |
|---|---|---|---|---|---|---|---|
| 1200 | 0.6681394207167403 | 0.9248895434462445 | 0.9695630829651448 | 0.000 | 2037 | 5.22 | measured |

status: ok

| tier | capacity (max U) | pass | fail | note |
|---|---|---|---|---|
| standard | 1200 | 1200 | – | search cap reached: the capacity is at least this |

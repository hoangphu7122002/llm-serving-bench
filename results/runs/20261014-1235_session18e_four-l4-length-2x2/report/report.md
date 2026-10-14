# GPU session 20261014-1235_session18e_four-l4-length-2x2

Code: `69da5a5`

## Steps

```
record ok 26 s
validate ok 812 s
```

## Probe (F6): not run

## Quality (F7): not run

## Capacity (F8): not run

## Capacity search: 1 levels (U = 800..800), real think time

attainment = share of requests meeting the tier's SLO (pass ≥ 0.90)

| U | strict | standard | relaxed | n | client lag p99 ms | source |
|---|---|---|---|---|---|---|
| 800 | 0.7697416974169742 | 0.9564575645756458 | 0.9904059040590406 | 1355 | 42.61 | measured |

status: ok

| tier | capacity (max U) | pass | fail | note |
|---|---|---|---|---|
| standard | 800 | 800 | – | search cap reached: the capacity is at least this |

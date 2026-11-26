# GPU session dry-20261127-0007_session99_l40s-box-length-trtllm

## Steps

```
validate ok 5 s
```

## Probe (F6): not run

## Quality (F7): not run

## Capacity (F8): not run

## Capacity search: 3 levels (U = 1..4), real think time

attainment = share of requests meeting the tier's SLO (pass ≥ 0.90)

reject rate = share of requests refused with 503 by admission control; they count as FAILED in the attainment (denominator = every request sent). The attainment of admitted requests alone is never a verdict.

| U | standard | reject rate | n | client lag p99 ms | source |
|---|---|---|---|---|---|
| 1 | 1.0 | 0.000 | 3 | 1.05 | measured |
| 2 | 1.0 | 0.000 | 7 | 0.71 | measured |
| 4 | 1.0 | 0.000 | 12 | 1.01 | measured |

status: ok

| tier | capacity (max U) | pass | fail | note |
|---|---|---|---|---|
| standard | 4 | 4 | – | search cap reached: the capacity is at least this |

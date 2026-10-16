# GPU session 20261016-1555_session27c_one-l4-vlm-capacity-sglang

Code: `723f268`

## Steps

```
record ok 15 s
validate ok 2013 s
```

## Probe (F6): not run

## Quality (F7): not run

## Capacity (F8): not run

## Capacity search: 3 levels (U = 300..400), real think time

attainment = share of requests meeting the tier's SLO (pass ≥ 0.90)

reject rate = share of requests refused with 503 by admission control; they count as FAILED in the attainment (denominator = every request sent). The attainment of admitted requests alone is never a verdict.

| U | strict | standard | relaxed | reject rate | n | client lag p99 ms | source |
|---|---|---|---|---|---|---|---|
| 300 | 0.125 | 0.9961538461538462 | 0.9980769230769231 | 0.000 | 520 | 30.74 | measured |
| 350 | 0.058922558922558925 | 0.9579124579124579 | 0.9983164983164983 | 0.000 | 594 | 33.79 | measured |
| 400 | 0.012693935119887164 | 0.7559943582510579 | 0.995768688293371 | 0.000 | 709 | 32.6 | measured |

status: ok

| tier | capacity (max U) | pass | fail | note |
|---|---|---|---|---|
| standard | 350 | 350 | 400 | searched |

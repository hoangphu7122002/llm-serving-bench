# GPU session 20261012-1058_session13a_lora-cap-a

## Steps

```
loras ok 80 s
validate ok 2014 s
```

## Probe (F6): not run

## Quality (F7): not run

## Capacity (F8): not run

## Validation: 3 levels (U = 150..300), real think time

attainment = share of requests meeting the tier's SLO (pass ≥ 0.90)

| U | strict | standard | relaxed | n | client lag p99 ms | source |
|---|---|---|---|---|---|---|
| 150 | 0.6744186046511628 | 0.8704318936877077 | 0.9501661129568106 | 301 | 2.17 | measured |
| 225 | 0.6647398843930635 | 0.9248554913294798 | 1.0 | 346 | 2.18 | measured |
| 300 | 0.4831013916500994 | 0.7952286282306164 | 0.974155069582505 | 503 | 10.13 | measured |

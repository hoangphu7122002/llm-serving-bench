# GPU session 20261012-1058_session14b_lora-cap-vllm

## Steps

```
loras ok 4 s
validate ok 2659 s
```

## Probe (F6): not run

## Quality (F7): not run

## Capacity (F8): not run

## Validation: 4 levels (U = 225..450), real think time

attainment = share of requests meeting the tier's SLO (pass ≥ 0.90)

| U | strict | standard | relaxed | n | client lag p99 ms | source |
|---|---|---|---|---|---|---|
| 225 | 0.46368715083798884 | 0.8603351955307262 | 0.9385474860335196 | 358 | 2.43 | measured |
| 300 | 0.31809145129224653 | 0.7495029821073559 | 0.9642147117296223 | 503 | 8.43 | measured |
| 375 | 0.249185667752443 | 0.739413680781759 | 0.9120521172638436 | 614 | 15.71 | measured |
| 450 | 0.18899858956276447 | 0.6685472496473907 | 0.9365303244005642 | 709 | 23.92 | measured |

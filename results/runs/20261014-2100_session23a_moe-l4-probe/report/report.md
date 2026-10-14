# GPU session 20261014-2100_session23a_moe-l4-probe_session23a_moe-l4-probe

Code: `17e137f`

## Steps

```
record ok 20 s
probe ok 1472 s
```

## Probe (F6)

| variant | concurrency | status | n | ttft_p90_ms | tpot_p50_ms | tpot_p90_ms | itl_p99_ms | stall_pct | att_standard |
|---|---|---|---|---|---|---|---|---|---|
| ep2 | 1 | ok | 101 | 759.7 | 12.1 | 12.9 | 15.9 | 0.0 | 0.9604 |
| ep2 | 4 | ok | 104 | 2185.0 | 24.8 | 41.5 | 103.1 | 2.29 | 0.7692 |
| ep2 | 8 | ok | 108 | 2050.3 | 38.6 | 67.2 | 106.9 | 6.07 | 0.5833 |
| ep2 | 16 | ok | 116 | 7483.6 | 87.2 | 98.2 | 114.1 | 36.42 | 0.0172 |
| tp2 | 1 | ok | 101 | 731.1 | 11.1 | 11.8 | 14.6 | 0.0 | 0.9604 |
| tp2 | 4 | ok | 104 | 2095.4 | 23.0 | 38.9 | 100.2 | 1.11 | 0.7981 |
| tp2 | 8 | ok | 107 | 2107.5 | 36.4 | 63.0 | 103.8 | 2.89 | 0.6729 |
| tp2 | 16 | ok | 116 | 7275.9 | 85.3 | 95.8 | 111.0 | 25.64 | 0.0172 |

![probe](fig_probe.png)

## Quality (F7): not run

## Capacity (F8): not run

## Validation: not run

# GPU session 20261008-2029

Code: `b87186a`

## Probe (F6)

| variant | concurrency | status | n | ttft_p90_ms | tpot_p50_ms | tpot_p90_ms | itl_p99_ms | stall_pct | att_standard |
|---|---|---|---|---|---|---|---|---|---|
| eagle3-2507 | 1 | ok | 44 | 1114.0 | 41.2 | 45.2 | 47.4 | 0.0 | 0.9091 |
| eagle3-2507 | 4 | ok | 104 | 740.0 | 49.0 | 69.0 | 379.6 | 2.54 | 0.5096 |
| eagle3-2507 | 8 | ok | 108 | 1088.5 | 59.0 | 96.6 | 782.8 | 5.52 | 0.2037 |
| eagle3-2507 | 16 | ok | 115 | 1199.9 | 104.9 | 182.1 | 834.2 | 22.12 | 0.0783 |
| flashinfer-chunk512-mixed | 1 | ok | 25 | 1616.8 | 33.9 | 37.0 | 37.7 | 0.0 | 0.84 |
| flashinfer-chunk512-mixed | 4 | ok | 104 | 965.0 | 40.0 | 52.7 | 135.7 | 4.04 | 0.7981 |
| flashinfer-chunk512-mixed | 8 | ok | 108 | 1839.0 | 44.1 | 62.0 | 150.5 | 10.07 | 0.6019 |
| flashinfer-chunk512-mixed | 16 | ok | 115 | 2210.8 | 68.1 | 108.1 | 161.8 | 20.59 | 0.287 |
| flashinfer-memfrac080 | 1 | ok | 25 | 1222.5 | 33.9 | 37.0 | 37.8 | 0.02 | 0.84 |
| flashinfer-memfrac080 | 4 | ok | 104 | 722.2 | 40.9 | 51.2 | 92.0 | 0.89 | 0.8558 |
| flashinfer-memfrac080 | 8 | ok | 108 | 860.3 | 45.0 | 67.4 | 322.3 | 2.19 | 0.6389 |
| flashinfer-memfrac080 | 16 | ok | 115 | 844.6 | 61.8 | 106.3 | 713.2 | 4.35 | 0.2522 |
| flashinfer-mixed | 1 | ok | 25 | 1224.4 | 33.9 | 37.2 | 37.8 | 0.0 | 0.84 |
| flashinfer-mixed | 4 | ok | 104 | 814.1 | 39.9 | 50.2 | 99.3 | 1.01 | 0.8462 |
| flashinfer-mixed | 8 | ok | 108 | 1127.7 | 43.3 | 62.5 | 488.6 | 2.3 | 0.7037 |
| flashinfer-mixed | 16 | ok | 114 | 895.1 | 59.4 | 97.5 | 690.5 | 4.19 | 0.307 |
| triton-pytorch | 1 | ok | 24 | 1038.4 | 33.9 | 37.1 | 37.8 | 0.0 | 0.875 |
| triton-pytorch | 4 | ok | 104 | 751.0 | 41.1 | 52.8 | 116.1 | 1.21 | 0.8365 |
| triton-pytorch | 8 | ok | 108 | 913.4 | 45.4 | 69.1 | 345.2 | 2.43 | 0.6574 |
| triton-pytorch | 16 | ok | 115 | 867.5 | 64.1 | 112.9 | 764.8 | 5.86 | 0.2348 |

![probe](fig_probe.png)

## Winner: `flashinfer-mixed` (C = 0)

no variant passed the standard SLO at any C; highest mean attainment 0.619

| variant | score C | mean attainment | flags |
|---|---|---|---|
| flashinfer-mixed | 0 | 0.619 | 3 |
| flashinfer-memfrac080 | 0 | 0.5823 | 3 |
| triton-pytorch | 0 | 0.5762 | 2 |
| flashinfer-chunk512-mixed | 0 | 0.5623 | 4 |
| eagle3-2507 | 0 | 0.2639 | 7 |

## Quality (F7)

not measured — the step failed: ValueError: Loaded weights leave no GPU memory for the KV cache under --mem-fraction-static=0.42. Raise --mem-fraction-static above 0.558 (minimum viable = 1 - available/pre = 0.5579). If using specul

| check | mean KL | top-1 agreement |
|---|---|---|

## Capacity (F8)

users = C·(R + Z̄)/R with Z̄ = mean think time (median as a sensitivity)

| config | tier | c_max | r_mean_s | users | users_median_z |
|---|---|---|---|---|---|
| baseline | strict | 0 | – | 0 | 0 |
| baseline | standard | 3 | 5.33 | 201 | 61 |
| baseline | relaxed | 11 | 8.4 | 471 | 146 |
| best | strict | 0 | – | 0 | 0 |
| best | standard | 3 | 4.99 | 214 | 65 |
| best | relaxed | 12 | 7.76 | 556 | 171 |

## Validation: U = 214 with real think time

does not hold: 41.6% met the standard tier (< 90%)

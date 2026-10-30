# Length and wait: TTFT by prompt bucket and by pending long prefill (plan 0.1), prefix hit by bucket (plan 0.2)

Recompute: `uv run --with pandas --with pyarrow python scripts/analysis/length_wait.py --runs <dir holding the run dirs> --out results/analysis/report/length-wait.md`

Miss = TTFT above the standard tier limit of the request's class (config/slo.yaml). Only ok requests. Pending = another request with >= 3000 prompt tokens was sent earlier and had no first token yet. Seeds pooled per (run, U). Every row is labelled with its source run.

## Runs that could not be computed

| run | reason |
|---|---|
| 24a | 20261014-2347_session24a_one-l4-edge-seeds: no per-request level parquet (heavy files live in the HF runs repo; only light level JSON is in git) |

## TTFT by bucket and pending flag

Recompute: `uv run --with pandas --with pyarrow python scripts/analysis/length_wait.py --runs <dir holding the run dirs> --out results/analysis/report/length-wait.md`

| run | engine | U | group | n | TTFT p50 s | TTFT p90 s | miss rate |
|---|---|---|---|---|---|---|---|
| 9a | ? | 450 | <1k | 293 | 0.045 | 0.084 | 0.000 |
| 9a | ? | 450 | 1-3k | 278 | 0.118 | 0.216 | 0.000 |
| 9a | ? | 450 | >=3k | 151 | 0.303 | 0.570 | 0.000 |
| 9a | ? | 450 | pending >=3k | 62 | 0.298 | 0.646 | 0.000 |
| 9a | ? | 450 | no >=3k pending | 660 | 0.073 | 0.297 | 0.000 |
| 9a | ? | 900 | <1k | 592 | 0.056 | 0.277 | 0.002 |
| 9a | ? | 900 | 1-3k | 572 | 0.145 | 0.363 | 0.000 |
| 9a | ? | 900 | >=3k | 336 | 0.369 | 0.625 | 0.000 |
| 9a | ? | 900 | pending >=3k | 292 | 0.356 | 0.735 | 0.003 |
| 9a | ? | 900 | no >=3k pending | 1208 | 0.097 | 0.368 | 0.000 |
| 9a | ? | 1350 | <1k | 856 | 0.078 | 0.522 | 0.018 |
| 9a | ? | 1350 | 1-3k | 816 | 0.193 | 0.623 | 0.012 |
| 9a | ? | 1350 | >=3k | 532 | 0.459 | 0.866 | 0.028 |
| 9a | ? | 1350 | pending >=3k | 772 | 0.484 | 0.970 | 0.051 |
| 9a | ? | 1350 | no >=3k pending | 1432 | 0.121 | 0.413 | 0.001 |
| 9b | ? | 450 | <1k | 293 | 0.053 | 0.096 | 0.000 |
| 9b | ? | 450 | 1-3k | 277 | 0.133 | 0.230 | 0.000 |
| 9b | ? | 450 | >=3k | 151 | 0.326 | 0.590 | 0.000 |
| 9b | ? | 450 | pending >=3k | 64 | 0.297 | 0.580 | 0.000 |
| 9b | ? | 450 | no >=3k pending | 657 | 0.083 | 0.321 | 0.000 |
| 9b | ? | 900 | <1k | 591 | 0.068 | 0.322 | 0.000 |
| 9b | ? | 900 | 1-3k | 572 | 0.156 | 0.418 | 0.005 |
| 9b | ? | 900 | >=3k | 336 | 0.379 | 0.654 | 0.000 |
| 9b | ? | 900 | pending >=3k | 313 | 0.368 | 0.845 | 0.010 |
| 9b | ? | 900 | no >=3k pending | 1186 | 0.110 | 0.380 | 0.000 |
| 9b | ? | 1350 | <1k | 855 | 0.087 | 0.556 | 0.014 |
| 9b | ? | 1350 | 1-3k | 816 | 0.210 | 0.626 | 0.013 |
| 9b | ? | 1350 | >=3k | 532 | 0.461 | 0.904 | 0.017 |
| 9b | ? | 1350 | pending >=3k | 767 | 0.510 | 0.963 | 0.042 |
| 9b | ? | 1350 | no >=3k pending | 1436 | 0.135 | 0.414 | 0.000 |
| 12a | ? | 260 | <1k | 544 | 0.130 | 0.848 | 0.079 |
| 12a | ? | 260 | 1-3k | 513 | 0.420 | 1.159 | 0.090 |
| 12a | ? | 260 | >=3k | 347 | 0.997 | 2.034 | 0.184 |
| 12a | ? | 260 | pending >=3k | 310 | 1.101 | 2.879 | 0.394 |
| 12a | ? | 260 | no >=3k pending | 1094 | 0.265 | 1.047 | 0.028 |
| 12a | ? | 560 | <1k | 1131 | 0.649 | 4.199 | 0.404 |
| 12a | ? | 560 | 1-3k | 1060 | 1.002 | 3.847 | 0.380 |
| 12a | ? | 560 | >=3k | 695 | 1.747 | 4.750 | 0.488 |
| 12a | ? | 560 | pending >=3k | 1489 | 2.174 | 6.060 | 0.730 |
| 12a | ? | 560 | no >=3k pending | 1397 | 0.461 | 1.509 | 0.080 |
| 12b | ? | 320 | <1k | 649 | 0.168 | 1.309 | 0.134 |
| 12b | ? | 320 | 1-3k | 625 | 0.430 | 1.409 | 0.093 |
| 12b | ? | 320 | >=3k | 372 | 1.154 | 2.150 | 0.226 |
| 12b | ? | 320 | pending >=3k | 418 | 1.291 | 5.057 | 0.474 |
| 12b | ? | 320 | no >=3k pending | 1228 | 0.278 | 1.091 | 0.025 |
| 12b | ? | 615 | <1k | 1157 | 0.656 | 3.511 | 0.403 |
| 12b | ? | 615 | 1-3k | 1178 | 0.886 | 3.703 | 0.354 |
| 12b | ? | 615 | >=3k | 726 | 1.790 | 4.537 | 0.519 |
| 12b | ? | 615 | pending >=3k | 1599 | 2.206 | 4.692 | 0.725 |
| 12b | ? | 615 | no >=3k pending | 1462 | 0.447 | 1.323 | 0.068 |
| 32a | ? | 320 | <1k | 191 | 0.171 | 0.800 | 0.073 |
| 32a | ? | 320 | 1-3k | 245 | 0.380 | 0.929 | 0.061 |
| 32a | ? | 320 | >=3k | 103 | 0.971 | 1.888 | 0.194 |
| 32a | ? | 320 | pending >=3k | 98 | 0.942 | 2.111 | 0.388 |
| 32a | ? | 320 | no >=3k pending | 441 | 0.277 | 0.944 | 0.025 |
| 32b | ? | 320 | <1k | 190 | 0.158 | 0.915 | 0.095 |
| 32b | ? | 320 | 1-3k | 246 | 0.314 | 0.922 | 0.049 |
| 32b | ? | 320 | >=3k | 103 | 0.969 | 1.930 | 0.146 |
| 32b | ? | 320 | pending >=3k | 93 | 1.127 | 2.151 | 0.398 |
| 32b | ? | 320 | no >=3k pending | 446 | 0.198 | 0.928 | 0.018 |
| 33a | ? | 520 | <1k | 293 | 0.226 | 1.310 | 0.188 |
| 33a | ? | 520 | 1-3k | 342 | 0.567 | 1.602 | 0.184 |
| 33a | ? | 520 | >=3k | 203 | 1.122 | 2.239 | 0.261 |
| 33a | ? | 520 | pending >=3k | 296 | 1.203 | 2.472 | 0.490 |
| 33a | ? | 520 | no >=3k pending | 542 | 0.347 | 1.107 | 0.048 |
| 33b | ? | 520 | <1k | 293 | 0.212 | 1.541 | 0.157 |
| 33b | ? | 520 | 1-3k | 339 | 0.508 | 1.638 | 0.153 |
| 33b | ? | 520 | >=3k | 203 | 1.193 | 2.164 | 0.256 |
| 33b | ? | 520 | pending >=3k | 275 | 1.317 | 2.306 | 0.462 |
| 33b | ? | 520 | no >=3k pending | 560 | 0.267 | 1.154 | 0.041 |

## Prefix-cache hit by bucket (cached tokens / prompt tokens)

Recompute: `uv run --with pandas --with pyarrow python scripts/analysis/length_wait.py --runs <dir holding the run dirs> --out results/analysis/report/length-wait.md`

| run | engine | U | bucket | n reported | prefix hit |
|---|---|---|---|---|---|
| 9b | ? | 450 | <1k | 293 | 0.274 |
| 9b | ? | 450 | 1-3k | 277 | 0.270 |
| 9b | ? | 450 | >=3k | 151 | 0.113 |
| 9b | ? | 450 | all | 721 | 0.188 |
| 9b | ? | 900 | <1k | 591 | 0.274 |
| 9b | ? | 900 | 1-3k | 572 | 0.234 |
| 9b | ? | 900 | >=3k | 336 | 0.114 |
| 9b | ? | 900 | all | 1499 | 0.172 |
| 9b | ? | 1350 | <1k | 855 | 0.204 |
| 9b | ? | 1350 | 1-3k | 816 | 0.155 |
| 9b | ? | 1350 | >=3k | 532 | 0.083 |
| 9b | ? | 1350 | all | 2203 | 0.118 |
| 12b | ? | 320 | <1k | 649 | 0.232 |
| 12b | ? | 320 | 1-3k | 625 | 0.197 |
| 12b | ? | 320 | >=3k | 372 | 0.067 |
| 12b | ? | 320 | all | 1646 | 0.129 |
| 12b | ? | 615 | <1k | 1157 | 0.158 |
| 12b | ? | 615 | 1-3k | 1178 | 0.149 |
| 12b | ? | 615 | >=3k | 726 | 0.074 |
| 12b | ? | 615 | all | 3061 | 0.107 |
| 32a | ? | 320 | <1k | 191 | 0.314 |
| 32a | ? | 320 | 1-3k | 245 | 0.324 |
| 32a | ? | 320 | >=3k | 103 | 0.127 |
| 32a | ? | 320 | all | 539 | 0.233 |
| 32b | ? | 320 | <1k | 190 | 0.454 |
| 32b | ? | 320 | 1-3k | 246 | 0.489 |
| 32b | ? | 320 | >=3k | 103 | 0.191 |
| 32b | ? | 320 | all | 539 | 0.348 |
| 33a | ? | 520 | <1k | 293 | 0.206 |
| 33a | ? | 520 | 1-3k | 342 | 0.202 |
| 33a | ? | 520 | >=3k | 203 | 0.127 |
| 33a | ? | 520 | all | 838 | 0.162 |
| 33b | ? | 520 | <1k | 293 | 0.385 |
| 33b | ? | 520 | 1-3k | 339 | 0.374 |
| 33b | ? | 520 | >=3k | 203 | 0.216 |
| 33b | ? | 520 | all | 835 | 0.289 |

## Answer identity (plan 0.3): 32a vs 32b, 33a vs 33b

Recompute: `scripts/analysis/answers_compare.sh <out_dir> <runs_root> (after pulling the answers.parquet files)`

| run | answer files |
|---|---|
| 32a | ok |
| 32b | ok |
| 33a | ok |
| 33b | ok |

Files present: run `scripts/analysis/answers_compare.sh` (its run list is hard-coded to sessions 8/9; add 32/33 groups) and read its answers-*.md.

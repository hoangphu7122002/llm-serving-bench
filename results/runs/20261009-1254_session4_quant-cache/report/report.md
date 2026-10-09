# GPU session 20261009-1254_session4_quant-cache

Code: `d44dd01`

## Steps

```
preflight ok 0 s
quality ok 0 s
probe ok 1 s
winner ok 0 s
capacity ok 324 s
validate ok 1017 s
cache ok 2943 s
```

## Preflight

| check | ok |
|---|---|
| int4_ok | False |
| hicache_ok | True |
| generate_ok | True |

- int4: HTTPStatusError: Client error '400 Bad Request' for url 'http://127.0.0.1:60093/v1/chat/completions'

## Probe (F6)

| variant | concurrency | status | n | ttft_p90_ms | tpot_p50_ms | tpot_p90_ms | itl_p99_ms | stall_pct | att_standard |
|---|---|---|---|---|---|---|---|---|---|
| bf16 | 4 | ok | 104 | 1206.1 | 38.3 | 53.0 | 315.2 | 1.44 | 0.8173 |
| bf16 | 8 | ok | 108 | 871.8 | 44.5 | 60.1 | 456.1 | 2.27 | 0.6204 |
| bf16 | 16 | ok | 118 | 1234.6 | 81.0 | 113.2 | 727.3 | 7.57 | 0.2288 |
| bf16 | 32 | ok | 134 | 3707.5 | 120.0 | 215.1 | 750.8 | 11.36 | 0.0672 |
| bf16-t07 | 8 | ok | 108 | 847.9 | 43.8 | 61.0 | 454.9 | 2.26 | 0.6389 |
| fp8 | 4 | ok | 104 | 686.9 | 24.4 | 34.7 | 183.2 | 1.4 | 0.9423 |
| fp8 | 8 | ok | 110 | 723.1 | 27.1 | 40.6 | 362.7 | 2.08 | 0.9182 |
| fp8 | 16 | ok | 178 | 866.6 | 44.0 | 76.1 | 598.0 | 4.92 | 0.5843 |
| fp8 | 32 | ok | 195 | 1347.4 | 87.1 | 137.2 | 618.3 | 11.45 | 0.2154 |
| fp8-chunk256 | 4 | ok | 104 | 964.6 | 24.7 | 31.6 | 66.3 | 0.09 | 0.9615 |
| fp8-chunk256 | 8 | ok | 108 | 1098.9 | 27.7 | 36.5 | 71.7 | 0.16 | 0.9259 |
| fp8-chunk256 | 16 | ok | 163 | 3218.1 | 51.6 | 64.5 | 77.2 | 0.19 | 0.3436 |
| fp8-chunk256 | 32 | ok | 156 | 8287.5 | 58.4 | 64.1 | 78.0 | 0.28 | 0.0 |

![probe](fig_probe.png)

## Winner: `fp8` (C = 8)

tie at C=8 with fp8-chunk256; higher mean attainment (0.665 > 0.558)

| variant | score C | mean attainment | flags |
|---|---|---|---|
| fp8 | 8 | 0.6651 | 4 |
| fp8-chunk256 | 8 | 0.5577 | 5 |
| bf16 | 0 | 0.4334 | 3 |

Allowed to win (quality gate): bf16, fp8, fp8-chunk256

## Quality pack (vs bf16)

| label | chat acc % | chat PPL | chat agree % | chat div (words) | rag acc % | rag PPL | rag needle % | rag quote % | code acc % | code PPL | code line exact % | code line valid % | code instr valid % | repetitive % | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bf16 | 49.9 | 15.4 | – | – | 53.4 | 10.1 | 0.00 | 0.00 | – | – | 0.00 | 0.00 | 0.00 | – | 353 |
| bf16-noise | 49.9 | 15.4 | – | – | 54.7 | 9.45 | 100.0 | 72.0 | 74.6 | 3.49 | 28.0 | 84.0 | 90.0 | 0.00 | 0 |
| fp8 | 49.4 | 15.4 | – | – | 54.3 | 9.49 | 100.0 | 72.0 | 74.5 | 3.52 | 27.0 | 80.0 | 90.0 | 0.00 | 0 |

- **bf16-noise** vs bf16: chat acc % +0.0 pt · chat PPL -0.0 % · chat agree % – pt · chat div (words) – · rag acc % +1.2 pt · rag PPL -6.3 % · rag needle % +100.0 pt · rag quote % +72.0 pt · code acc % – pt · code PPL – % · code line exact % +28.0 pt · code line valid % +84.0 pt · code instr valid % +90.0 pt · repetitive % – pt · errors -353.0
- **fp8** vs bf16: chat acc % -0.5 pt · chat PPL +0.1 % · chat agree % – pt · chat div (words) – · rag acc % +0.9 pt · rag PPL -5.9 % · rag needle % +100.0 pt · rag quote % +72.0 pt · code acc % – pt · code PPL – % · code line exact % +27.0 pt · code line valid % +80.0 pt · code instr valid % +90.0 pt · repetitive % – pt · errors -353.0

Metrics and thresholds: docs/ops/quality-pack.md

### Gate

| label | gate | reasons |
|---|---|---|
| bf16 | PASS | reference |
| bf16-noise | PASS | code_acc not measured; code_ppl not measured; chat_agree not measured |
| fp8 | PASS | code_acc not measured; code_ppl not measured; chat_agree not measured |

## Capacity (F8)

users = C·(R + Z̄)/R with Z̄ = mean think time (median as a sensitivity)

| config | tier | c_max | r_mean_s | users | users_median_z |
|---|---|---|---|---|---|
| best | strict | 2 | 3.23 | 219 | 66 |
| best | standard | 5 | 3.57 | 498 | 149 |
| best | relaxed | 26 | 7.19 | 1297 | 398 |

## Validation: U = 498 with real think time

does not hold: 75.7% met the standard tier (< 90%)

## Prefix cache / HiCache (F9 + F25): same U, real think time

prefix_hit = share of prompt tokens served from the cache; follow-up = turns ≥ 2

| run | users | n | att_standard | ttft_p50_ms | ttft_p90_ms | followup_ttft_p50_ms | prefix_hit |
|---|---|---|---|---|---|---|---|
| cache-hicache | 498 | 826 | 0.782 | 342 | 1268 | 226 | 0.146 |
| cache-off | 498 | 826 | 0.695 | 388 | 1219 | 359 | – |
| cache-on | 498 | 826 | 0.777 | 324 | 1032 | 216 | 0.149 |

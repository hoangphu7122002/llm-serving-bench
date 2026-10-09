# GPU session 20261009-1555_session4c_int4

Code: `15a3701`

## Steps

```
preflight ok 93 s
quality ok 456 s
probe ok 932 s
winner ok 1 s
```

## Preflight

| check | ok |
|---|---|
| int4_ok | True |
| hicache_ok | False |
| generate_ok | True |

- fp8-kvfp4: lang/lib/python3.12/site-packages/sglang/srt/arg_groups/pipeline.py", line 272, in run_resolution_pipeline

## Probe (F6)

| variant | concurrency | status | n | ttft_p90_ms | tpot_p50_ms | tpot_p90_ms | itl_p99_ms | stall_pct | att_standard |
|---|---|---|---|---|---|---|---|---|---|
| fp8 | 4 | ok | 104 | 995.0 | 23.9 | 39.5 | 230.8 | 1.37 | 0.9231 |
| fp8 | 8 | ok | 110 | 739.9 | 27.5 | 41.5 | 370.8 | 2.16 | 0.9091 |
| fp8 | 16 | ok | 178 | 972.1 | 42.2 | 78.1 | 585.3 | 4.76 | 0.5955 |
| fp8 | 32 | ok | 194 | 1470.5 | 90.1 | 146.2 | 626.8 | 12.14 | 0.2062 |
| int4-kvfp8 | 4 | ok | 104 | 1078.7 | 15.2 | 25.5 | 229.8 | 1.59 | 0.9423 |
| int4-kvfp8 | 8 | ok | 135 | 845.0 | 18.3 | 36.3 | 457.6 | 2.16 | 0.9185 |
| int4-kvfp8 | 16 | ok | 166 | 1224.1 | 40.4 | 78.6 | 742.4 | 5.34 | 0.5482 |
| int4-kvfp8 | 32 | ok | 169 | 1749.8 | 97.9 | 183.2 | 772.4 | 11.64 | 0.213 |

![probe](fig_probe.png)

## Winner: `fp8` (C = 0)

fallback: probe or winner failed

| variant | score C | mean attainment | flags |
|---|---|---|---|

## Quality pack (vs bf16)

| label | chat acc % | chat PPL | chat agree % | chat div (words) | rag acc % | rag PPL | rag needle % | rag quote % | code acc % | code PPL | code line exact % | code line valid % | code instr valid % | repetitive % | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bf16 | 49.9 | 15.4 | 100.0 | 90.0 | 54.6 | 9.46 | 100.0 | 76.0 | 74.6 | 3.49 | 28.0 | 84.0 | 90.0 | 0.00 | 0 |
| fp8 | 49.4 | 15.4 | 12.0 | 10.0 | 54.3 | 9.49 | 100.0 | 74.0 | 74.5 | 3.52 | 27.0 | 80.0 | 86.0 | 0.00 | 0 |
| int4-kvfp8 | 48.9 | 17.1 | 4.00 | 5.00 | 53.4 | 9.97 | 100.0 | 74.0 | 73.5 | 3.67 | 27.0 | 83.0 | 86.0 | 0.00 | 0 |

- **fp8** vs bf16: chat acc % -0.5 pt · chat PPL +0.1 % · chat agree % -88.0 pt · chat div (words) -80.0 · rag acc % -0.3 pt · rag PPL +0.3 % · rag needle % +0.0 pt · rag quote % -2.0 pt · code acc % -0.0 pt · code PPL +0.8 % · code line exact % -1.0 pt · code line valid % -4.0 pt · code instr valid % -4.0 pt · repetitive % +0.0 pt · errors +0.0
- **int4-kvfp8** vs bf16: chat acc % -1.1 pt · chat PPL +10.9 % · chat agree % -96.0 pt · chat div (words) -85.0 · rag acc % -1.2 pt · rag PPL +5.3 % · rag needle % +0.0 pt · rag quote % -2.0 pt · code acc % -1.1 pt · code PPL +5.3 % · code line exact % -1.0 pt · code line valid % -1.0 pt · code instr valid % -4.0 pt · repetitive % +0.0 pt · errors +0.0

Metrics and thresholds: docs/ops/quality-pack.md

### Gate

| label | gate | reasons |
|---|---|---|
| bf16 | PASS | reference |
| fp8 | FAIL | chat_agree 12.0 < 60.0; line_valid 80.0 < 82.0 (ref 84.0 − 2.0 pt); instr_valid 86.0 < 88.0 (ref 90.0 − 2.0 pt) |
| int4-kvfp8 | FAIL | chat_acc 48.9 < 48.9 (ref 49.9 − 1.0 pt); rag_acc 53.4 < 53.6 (ref 54.6 − 1.0 pt); code_acc 73.5 < 73.6 (ref 74.6 − 1.0 pt); chat_ppl 17.082 > 15.864 (ref 15.402 + 3.0 %); rag_ppl 9.966 > 9.744 (ref 9.460 + 3.0 %); code_ppl 3.673 > 3.593 (ref 3.489 + 3.0 %); chat_agree 4.0 < 60.0; instr_valid 86.0 < 88.0 (ref 90.0 − 2.0 pt) |

## Capacity (F8): not run

## Validation: not run

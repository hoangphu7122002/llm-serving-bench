# Load-test answers — 20261009-1555_session4c_int4

| config | level | class | valid % | repetitive % | agree % | divergence (words) | pairs | canary identical % | n |
|---|---|---|---|---|---|---|---|---|---|
| fp8 | C=4 | all | 98.1 | 0.0 | ref | ref | — | 50.0 (4) | 105 |
| fp8 | C=4 | chat | 98.6 | 0.0 | ref | ref | — | — | 74 |
| fp8 | C=4 | code | 92.9 | 0.0 | ref | ref | — | — | 14 |
| fp8 | C=4 | rag | 100.0 | 0.0 | ref | ref | — | — | 17 |
| fp8 | C=8 | all | 99.4 | 0.6 | ref | ref | — | 66.7 (3) | 158 |
| fp8 | C=8 | chat | 99.2 | 0.8 | ref | ref | — | — | 118 |
| fp8 | C=8 | code | 100.0 | 0.0 | ref | ref | — | — | 16 |
| fp8 | C=8 | rag | 100.0 | 0.0 | ref | ref | — | — | 24 |
| fp8 | C=16 | all | 100.0 | 0.0 | ref | ref | — | 33.3 (3) | 230 |
| fp8 | C=16 | chat | 100.0 | 0.0 | ref | ref | — | — | 153 |
| fp8 | C=16 | code | 100.0 | 0.0 | ref | ref | — | — | 30 |
| fp8 | C=16 | rag | 100.0 | 0.0 | ref | ref | — | — | 47 |
| fp8 | C=32 | all | 100.0 | 0.4 | ref | ref | — | 33.3 (3) | 248 |
| fp8 | C=32 | chat | 100.0 | 0.7 | ref | ref | — | — | 151 |
| fp8 | C=32 | code | 100.0 | 0.0 | ref | ref | — | — | 38 |
| fp8 | C=32 | rag | 100.0 | 0.0 | ref | ref | — | — | 59 |
| int4-kvfp8 | C=4 | all | 100.0 | 1.4 | 32.8 | 3 | 58 | 100.0 (3) | 139 |
| int4-kvfp8 | C=4 | chat | 100.0 | 2.1 | 17.9 | 2 | 28 | — | 97 |
| int4-kvfp8 | C=4 | code | 100.0 | 0.0 | 46.2 | 4 | 13 | — | 18 |
| int4-kvfp8 | C=4 | rag | 100.0 | 0.0 | 47.1 | 3 | 17 | — | 24 |
| int4-kvfp8 | C=8 | all | 100.0 | 1.1 | 37.5 | 3 | 88 | 100.0 (3) | 183 |
| int4-kvfp8 | C=8 | chat | 100.0 | 1.4 | 20.8 | 2 | 48 | — | 139 |
| int4-kvfp8 | C=8 | code | 100.0 | 0.0 | 62.5 | 3 | 16 | — | 19 |
| int4-kvfp8 | C=8 | rag | 100.0 | 0.0 | 54.2 | 6 | 24 | — | 25 |
| int4-kvfp8 | C=16 | all | 99.1 | 0.0 | 39.0 | 4 | 136 | 100.0 (3) | 214 |
| int4-kvfp8 | C=16 | chat | 98.6 | 0.0 | 18.0 | 2 | 61 | — | 139 |
| int4-kvfp8 | C=16 | code | 100.0 | 0.0 | 56.7 | 3 | 30 | — | 30 |
| int4-kvfp8 | C=16 | rag | 100.0 | 0.0 | 55.6 | 7 | 45 | — | 45 |
| int4-kvfp8 | C=32 | all | 100.0 | 0.0 | 38.6 | 4 | 158 | 66.7 (3) | 217 |
| int4-kvfp8 | C=32 | chat | 100.0 | 0.0 | 17.4 | 4 | 69 | — | 128 |
| int4-kvfp8 | C=32 | code | 100.0 | 0.0 | 61.1 | 3 | 36 | — | 36 |
| int4-kvfp8 | C=32 | rag | 100.0 | 0.0 | 50.9 | 7 | 53 | — | 53 |

Reference: `fp8` (agree % = ROUGE-L >= 0.8 on the same prompt_sha).
Metrics: src/quality/domain/load_checks.py · docs/ops/quality-pack.md

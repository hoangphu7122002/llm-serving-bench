# Load-test answers — 20261011-1753_session8a_validate-u-chunk256

| config | level | class | valid % | repetitive % | agree % | divergence (words) | pairs | canary identical % | n |
|---|---|---|---|---|---|---|---|---|---|
| validate | U=150 | all | 98.3 | 0.7 | — | — | 0 | 47.6 (21) | 296 |
| validate | U=150 | chat | 97.9 | 1.1 | — | — | 0 | — | 187 |
| validate | U=150 | code | 97.7 | 0.0 | — | — | 0 | — | 44 |
| validate | U=150 | rag | 100.0 | 0.0 | — | — | 0 | — | 65 |
| validate | U=225 | all | 100.0 | 0.3 | — | — | 0 | 85.7 (21) | 360 |
| validate | U=225 | chat | 100.0 | 0.5 | — | — | 0 | — | 211 |
| validate | U=225 | code | 100.0 | 0.0 | — | — | 0 | — | 66 |
| validate | U=225 | rag | 100.0 | 0.0 | — | — | 0 | — | 83 |
| validate | U=600 | all | 99.9 | 0.9 | — | — | 0 | 35.0 (20) | 999 |
| validate | U=600 | chat | 99.8 | 1.4 | — | — | 0 | — | 621 |
| validate | U=600 | code | 100.0 | 0.0 | — | — | 0 | — | 173 |
| validate | U=600 | rag | 100.0 | 0.0 | — | — | 0 | — | 205 |
| validate | U=750 | all | 99.4 | 0.3 | — | — | 0 | 61.1 (18) | 1251 |
| validate | U=750 | chat | 99.2 | 0.5 | — | — | 0 | — | 761 |
| validate | U=750 | code | 99.5 | 0.0 | — | — | 0 | — | 217 |
| validate | U=750 | rag | 100.0 | 0.0 | — | — | 0 | — | 273 |
| validate | U=900 | all | 99.6 | 0.2 | — | — | 0 | 46.2 (13) | 1374 |
| validate | U=900 | chat | 99.3 | 0.4 | — | — | 0 | — | 849 |
| validate | U=900 | code | 100.0 | 0.0 | — | — | 0 | — | 232 |
| validate | U=900 | rag | 100.0 | 0.0 | — | — | 0 | — | 293 |

Reference: `fp8` (agree % = ROUGE-L >= 0.8 on the same prompt_sha).
Metrics: src/quality/domain/load_checks.py · docs/ops/quality-pack.md

# Load-test answers — 20261009-1701_session4d_validate-u

| config | level | class | valid % | repetitive % | agree % | divergence (words) | pairs | canary identical % | n |
|---|---|---|---|---|---|---|---|---|---|
| validate | U=300 | all | 99.2 | 0.4 | — | — | 0 | 61.9 (21) | 529 |
| validate | U=300 | chat | 98.8 | 0.6 | — | — | 0 | — | 324 |
| validate | U=300 | code | 100.0 | 0.0 | — | — | 0 | — | 90 |
| validate | U=300 | rag | 100.0 | 0.0 | — | — | 0 | — | 115 |
| validate | U=375 | all | 99.5 | 0.0 | — | — | 0 | 65.0 (20) | 629 |
| validate | U=375 | chat | 99.5 | 0.0 | — | — | 0 | — | 387 |
| validate | U=375 | code | 99.1 | 0.0 | — | — | 0 | — | 107 |
| validate | U=375 | rag | 100.0 | 0.0 | — | — | 0 | — | 135 |
| validate | U=450 | all | 99.9 | 0.3 | — | — | 0 | 42.9 (21) | 748 |
| validate | U=450 | chat | 99.8 | 0.4 | — | — | 0 | — | 475 |
| validate | U=450 | code | 100.0 | 0.0 | — | — | 0 | — | 123 |
| validate | U=450 | rag | 100.0 | 0.0 | — | — | 0 | — | 150 |

Reference: `fp8` (agree % = ROUGE-L >= 0.8 on the same prompt_sha).
Metrics: src/quality/domain/load_checks.py · docs/ops/quality-pack.md

# Load-test answers — 20261009-1913_session4e_validate-chunk

| config | level | class | valid % | repetitive % | agree % | divergence (words) | pairs | canary identical % | n |
|---|---|---|---|---|---|---|---|---|---|
| validate | U=300 | all | 98.5 | 0.0 | — | — | 0 | 61.9 (21) | 527 |
| validate | U=300 | chat | 97.5 | 0.0 | — | — | 0 | — | 323 |
| validate | U=300 | code | 100.0 | 0.0 | — | — | 0 | — | 89 |
| validate | U=300 | rag | 100.0 | 0.0 | — | — | 0 | — | 115 |
| validate | U=450 | all | 99.7 | 0.5 | — | — | 0 | 52.4 (21) | 747 |
| validate | U=450 | chat | 99.6 | 0.8 | — | — | 0 | — | 474 |
| validate | U=450 | code | 100.0 | 0.0 | — | — | 0 | — | 123 |
| validate | U=450 | rag | 100.0 | 0.0 | — | — | 0 | — | 150 |

Reference: `fp8` (agree % = ROUGE-L >= 0.8 on the same prompt_sha).
Metrics: src/quality/domain/load_checks.py · docs/ops/quality-pack.md

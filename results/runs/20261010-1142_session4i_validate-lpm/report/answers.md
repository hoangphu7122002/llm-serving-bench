# Load-test answers — 20261010-1142_session4i_validate-lpm

| config | level | class | valid % | repetitive % | agree % | divergence (words) | pairs | canary identical % | n |
|---|---|---|---|---|---|---|---|---|---|
| validate | U=450 | all | 99.3 | 0.4 | — | — | 0 | 45.0 (20) | 746 |
| validate | U=450 | chat | 98.9 | 0.6 | — | — | 0 | — | 473 |
| validate | U=450 | code | 100.0 | 0.0 | — | — | 0 | — | 123 |
| validate | U=450 | rag | 100.0 | 0.0 | — | — | 0 | — | 150 |

Reference: `fp8` (agree % = ROUGE-L >= 0.8 on the same prompt_sha).
Metrics: src/quality/domain/load_checks.py · docs/ops/quality-pack.md

# Load-test answers — 20261010-0957_session4f_validate-chunk512

| config | level | class | valid % | repetitive % | agree % | divergence (words) | pairs | canary identical % | n |
|---|---|---|---|---|---|---|---|---|---|
| validate | U=450 | all | 99.7 | 0.5 | — | — | 0 | 35.0 (20) | 748 |
| validate | U=450 | chat | 99.6 | 0.8 | — | — | 0 | — | 475 |
| validate | U=450 | code | 100.0 | 0.0 | — | — | 0 | — | 123 |
| validate | U=450 | rag | 100.0 | 0.0 | — | — | 0 | — | 150 |

Reference: `fp8` (agree % = ROUGE-L >= 0.8 on the same prompt_sha).
Metrics: src/quality/domain/load_checks.py · docs/ops/quality-pack.md

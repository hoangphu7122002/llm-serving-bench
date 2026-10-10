# Load-test answers — 20261010-0957_session4g_validate-chunk1024

| config | level | class | valid % | repetitive % | agree % | divergence (words) | pairs | canary identical % | n |
|---|---|---|---|---|---|---|---|---|---|
| validate | U=450 | all | 99.9 | 0.4 | — | — | 0 | 45.0 (20) | 747 |
| validate | U=450 | chat | 99.8 | 0.6 | — | — | 0 | — | 474 |
| validate | U=450 | code | 100.0 | 0.0 | — | — | 0 | — | 123 |
| validate | U=450 | rag | 100.0 | 0.0 | — | — | 0 | — | 150 |

Reference: `fp8` (agree % = ROUGE-L >= 0.8 on the same prompt_sha).
Metrics: src/quality/domain/load_checks.py · docs/ops/quality-pack.md

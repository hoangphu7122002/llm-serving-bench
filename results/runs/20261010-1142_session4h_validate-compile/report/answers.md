# Load-test answers — 20261010-1142_session4h_validate-compile

| config | level | class | valid % | repetitive % | agree % | divergence (words) | pairs | canary identical % | n |
|---|---|---|---|---|---|---|---|---|---|
| validate | U=450 | all | 99.2 | 0.1 | — | — | 0 | 55.0 (20) | 745 |
| validate | U=450 | chat | 98.7 | 0.2 | — | — | 0 | — | 473 |
| validate | U=450 | code | 100.0 | 0.0 | — | — | 0 | — | 122 |
| validate | U=450 | rag | 100.0 | 0.0 | — | — | 0 | — | 150 |

Reference: `fp8` (agree % = ROUGE-L >= 0.8 on the same prompt_sha).
Metrics: src/quality/domain/load_checks.py · docs/ops/quality-pack.md

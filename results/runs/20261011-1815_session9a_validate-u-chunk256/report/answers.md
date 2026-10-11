# Load-test answers — 20261011-1815_session9a_validate-u-chunk256

| config | level | class | valid % | repetitive % | agree % | divergence (words) | pairs | canary identical % | n |
|---|---|---|---|---|---|---|---|---|---|
| validate | U=450 | all | 99.7 | 0.4 | — | — | 0 | 71.4 (21) | 756 |
| validate | U=450 | chat | 99.6 | 0.6 | — | — | 0 | — | 482 |
| validate | U=450 | code | 100.0 | 0.0 | — | — | 0 | — | 123 |
| validate | U=450 | rag | 100.0 | 0.0 | — | — | 0 | — | 151 |
| validate | U=900 | all | 99.7 | 0.2 | — | — | 0 | 61.9 (21) | 1571 |
| validate | U=900 | chat | 99.5 | 0.3 | — | — | 0 | — | 992 |
| validate | U=900 | code | 100.0 | 0.0 | — | — | 0 | — | 261 |
| validate | U=900 | rag | 100.0 | 0.0 | — | — | 0 | — | 318 |
| validate | U=1350 | all | 99.5 | 0.4 | — | — | 0 | 28.6 (21) | 2338 |
| validate | U=1350 | chat | 99.3 | 0.6 | — | — | 0 | — | 1464 |
| validate | U=1350 | code | 99.7 | 0.0 | — | — | 0 | — | 374 |
| validate | U=1350 | rag | 100.0 | 0.0 | — | — | 0 | — | 500 |

Reference: `fp8` (agree % = ROUGE-L >= 0.8 on the same prompt_sha).
Metrics: src/quality/domain/load_checks.py · docs/ops/quality-pack.md

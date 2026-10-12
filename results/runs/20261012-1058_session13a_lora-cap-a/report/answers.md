# Load-test answers — 20261012-1058_session13a_lora-cap-a

| config | level | class | valid % | repetitive % | agree % | divergence (words) | pairs | canary identical % | n |
|---|---|---|---|---|---|---|---|---|---|
| validate | U=150 | all | 99.7 | 0.3 | — | — | 0 | 57.1 (21) | 303 |
| validate | U=150 | chat | 99.5 | 0.5 | — | — | 0 | — | 189 |
| validate | U=150 | code | 100.0 | 0.0 | — | — | 0 | — | 48 |
| validate | U=150 | rag | 100.0 | 0.0 | — | — | 0 | — | 66 |
| validate | U=225 | all | 99.2 | 0.0 | — | — | 0 | 57.1 (21) | 362 |
| validate | U=225 | chat | 98.6 | 0.0 | — | — | 0 | — | 216 |
| validate | U=225 | code | 100.0 | 0.0 | — | — | 0 | — | 58 |
| validate | U=225 | rag | 100.0 | 0.0 | — | — | 0 | — | 88 |
| validate | U=300 | all | 99.6 | 0.2 | — | — | 0 | 42.9 (21) | 527 |
| validate | U=300 | chat | 99.4 | 0.3 | — | — | 0 | — | 324 |
| validate | U=300 | code | 100.0 | 0.0 | — | — | 0 | — | 83 |
| validate | U=300 | rag | 100.0 | 0.0 | — | — | 0 | — | 120 |

Reference: `fp8` (agree % = ROUGE-L >= 0.8 on the same prompt_sha).
Metrics: src/quality/domain/load_checks.py · docs/ops/quality-pack.md

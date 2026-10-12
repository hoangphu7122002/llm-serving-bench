# Load-test answers — 20261012-1058_session13b_lora-cap-b

| config | level | class | valid % | repetitive % | agree % | divergence (words) | pairs | canary identical % | n |
|---|---|---|---|---|---|---|---|---|---|
| validate | U=150 | all | 99.3 | 0.0 | — | — | 0 | 65.0 (20) | 302 |
| validate | U=150 | chat | 98.9 | 0.0 | — | — | 0 | — | 188 |
| validate | U=150 | code | 100.0 | 0.0 | — | — | 0 | — | 48 |
| validate | U=150 | rag | 100.0 | 0.0 | — | — | 0 | — | 66 |
| validate | U=225 | all | 99.7 | 0.0 | — | — | 0 | 71.4 (21) | 362 |
| validate | U=225 | chat | 99.5 | 0.0 | — | — | 0 | — | 216 |
| validate | U=225 | code | 100.0 | 0.0 | — | — | 0 | — | 58 |
| validate | U=225 | rag | 100.0 | 0.0 | — | — | 0 | — | 88 |

Reference: `fp8` (agree % = ROUGE-L >= 0.8 on the same prompt_sha).
Metrics: src/quality/domain/load_checks.py · docs/ops/quality-pack.md

# Load-test answers — 20261012-1058_session13c_lora-cap-c

| config | level | class | valid % | repetitive % | agree % | divergence (words) | pairs | canary identical % | n |
|---|---|---|---|---|---|---|---|---|---|
| validate | U=150 | all | 99.0 | 0.3 | — | — | 0 | 42.9 (21) | 308 |
| validate | U=150 | chat | 98.9 | 0.6 | — | — | 0 | — | 181 |
| validate | U=150 | code | 98.4 | 0.0 | — | — | 0 | — | 61 |
| validate | U=150 | rag | 100.0 | 0.0 | — | — | 0 | — | 66 |
| validate | U=225 | all | 98.7 | 0.5 | — | — | 0 | 71.4 (21) | 388 |
| validate | U=225 | chat | 97.8 | 0.9 | — | — | 0 | — | 227 |
| validate | U=225 | code | 100.0 | 0.0 | — | — | 0 | — | 70 |
| validate | U=225 | rag | 100.0 | 0.0 | — | — | 0 | — | 91 |

Reference: `fp8` (agree % = ROUGE-L >= 0.8 on the same prompt_sha).
Metrics: src/quality/domain/load_checks.py · docs/ops/quality-pack.md

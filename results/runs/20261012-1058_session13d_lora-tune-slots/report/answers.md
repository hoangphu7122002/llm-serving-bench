# Load-test answers — 20261012-1058_session13d_lora-tune-slots

| config | level | class | valid % | repetitive % | agree % | divergence (words) | pairs | canary identical % | n |
|---|---|---|---|---|---|---|---|---|---|
| validate | U=225 | all | 99.2 | 0.0 | — | — | 0 | 75.0 (20) | 386 |
| validate | U=225 | chat | 98.7 | 0.0 | — | — | 0 | — | 225 |
| validate | U=225 | code | 100.0 | 0.0 | — | — | 0 | — | 70 |
| validate | U=225 | rag | 100.0 | 0.0 | — | — | 0 | — | 91 |

Reference: `fp8` (agree % = ROUGE-L >= 0.8 on the same prompt_sha).
Metrics: src/quality/domain/load_checks.py · docs/ops/quality-pack.md

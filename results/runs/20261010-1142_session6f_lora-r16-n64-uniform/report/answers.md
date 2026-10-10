# Load-test answers — 20261010-1142_session6f_lora-r16-n64-uniform

| config | level | class | valid % | repetitive % | agree % | divergence (words) | pairs | canary identical % | n |
|---|---|---|---|---|---|---|---|---|---|
| validate | U=450 | all | 99.3 | 0.0 | — | — | 0 | 31.6 (19) | 768 |
| validate | U=450 | chat | 99.2 | 0.0 | — | — | 0 | — | 471 |
| validate | U=450 | code | 99.2 | 0.0 | — | — | 0 | — | 133 |
| validate | U=450 | rag | 100.0 | 0.0 | — | — | 0 | — | 164 |

Reference: `fp8` (agree % = ROUGE-L >= 0.8 on the same prompt_sha).
Metrics: src/quality/domain/load_checks.py · docs/ops/quality-pack.md

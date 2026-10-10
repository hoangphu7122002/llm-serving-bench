# Load-test answers — 20261010-1142_session6c_lora-r16-n16-zipf

| config | level | class | valid % | repetitive % | agree % | divergence (words) | pairs | canary identical % | n |
|---|---|---|---|---|---|---|---|---|---|
| validate | U=450 | all | 99.3 | 0.3 | — | — | 0 | 31.6 (19) | 747 |
| validate | U=450 | chat | 98.9 | 0.4 | — | — | 0 | — | 470 |
| validate | U=450 | code | 100.0 | 0.0 | — | — | 0 | — | 124 |
| validate | U=450 | rag | 100.0 | 0.0 | — | — | 0 | — | 153 |

Reference: `fp8` (agree % = ROUGE-L >= 0.8 on the same prompt_sha).
Metrics: src/quality/domain/load_checks.py · docs/ops/quality-pack.md

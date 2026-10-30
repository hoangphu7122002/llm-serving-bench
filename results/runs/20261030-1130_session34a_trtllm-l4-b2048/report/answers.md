# Load-test answers — 20261030-1130_session34a_trtllm-l4-b2048

| config | level | class | valid % | repetitive % | agree % | divergence (words) | pairs | canary identical % | n |
|---|---|---|---|---|---|---|---|---|---|
| validate | rep1_U=150 | all | 100.0 | 0.3 | — | — | 0 | 80.0 (20) | 293 |
| validate | rep1_U=150 | chat | 100.0 | 0.6 | — | — | 0 | — | 171 |
| validate | rep1_U=150 | code | 100.0 | 0.0 | — | — | 0 | — | 50 |
| validate | rep1_U=150 | rag | 100.0 | 0.0 | — | — | 0 | — | 72 |
| validate | rep1_U=225 | all | 100.0 | 0.0 | — | — | 0 | 85.0 (20) | 429 |
| validate | rep1_U=225 | chat | 100.0 | 0.0 | — | — | 0 | — | 227 |
| validate | rep1_U=225 | code | 100.0 | 0.0 | — | — | 0 | — | 81 |
| validate | rep1_U=225 | rag | 100.0 | 0.0 | — | — | 0 | — | 121 |
| validate | rep1_U=300 | all | 100.0 | 0.0 | — | — | 0 | 95.0 (20) | 581 |
| validate | rep1_U=300 | chat | 100.0 | 0.0 | — | — | 0 | — | 338 |
| validate | rep1_U=300 | code | 100.0 | 0.0 | — | — | 0 | — | 102 |
| validate | rep1_U=300 | rag | 100.0 | 0.0 | — | — | 0 | — | 141 |

No reference given (`--reference <variant or level>`): agreement not computed.
Metrics: src/quality/domain/load_checks.py · docs/ops/quality-pack.md

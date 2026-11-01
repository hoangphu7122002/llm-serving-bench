# Load-test answers — 20261024-0020b_session32a_one-l4-vllm-offload-base

| config | level | class | valid % | repetitive % | agree % | divergence (words) | pairs | canary identical % | n |
|---|---|---|---|---|---|---|---|---|---|
| validate | rep1_U=320 | all | 100.0 | 0.2 | — | — | 0 | 100.0 (57) | 1712 |
| validate | rep1_U=320 | chat | 100.0 | 0.4 | — | — | 0 | — | 1131 |
| validate | rep1_U=320 | code | 100.0 | 0.0 | — | — | 0 | — | 255 |
| validate | rep1_U=320 | rag | 100.0 | 0.0 | — | — | 0 | — | 326 |

No reference given (`--reference <variant or level>`): agreement not computed.
Metrics: src/quality/domain/load_checks.py · docs/ops/quality-pack.md

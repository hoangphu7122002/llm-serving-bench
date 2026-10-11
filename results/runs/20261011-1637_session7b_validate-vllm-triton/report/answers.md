# Load-test answers — 20261011-1637_session7b_validate-vllm-triton

| config | level | class | valid % | repetitive % | agree % | divergence (words) | pairs | canary identical % | n |
|---|---|---|---|---|---|---|---|---|---|
| validate | U=450 | all | 100.0 | 0.3 | — | — | 0 | 100.0 (20) | 747 |
| validate | U=450 | chat | 100.0 | 0.4 | — | — | 0 | — | 473 |
| validate | U=450 | code | 100.0 | 0.0 | — | — | 0 | — | 123 |
| validate | U=450 | rag | 100.0 | 0.0 | — | — | 0 | — | 151 |

No reference given (`--reference <variant or level>`): agreement not computed.
Metrics: src/quality/domain/load_checks.py · docs/ops/quality-pack.md

# Load-test answers — 20261010-1632_session7a_validate-vllm

| config | level | class | valid % | repetitive % | agree % | divergence (words) | pairs | canary identical % | n |
|---|---|---|---|---|---|---|---|---|---|
| validate | U=450 | all | 100.0 | 0.1 | — | — | 0 | 100.0 (19) | 743 |
| validate | U=450 | chat | 100.0 | 0.2 | — | — | 0 | — | 470 |
| validate | U=450 | code | 100.0 | 0.0 | — | — | 0 | — | 123 |
| validate | U=450 | rag | 100.0 | 0.0 | — | — | 0 | — | 150 |

No reference given (`--reference <variant or level>`): agreement not computed.
Metrics: src/quality/domain/load_checks.py · docs/ops/quality-pack.md

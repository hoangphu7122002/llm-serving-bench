# Load-test answers — 20261011-1815_session9b_validate-u-vllm

| config | level | class | valid % | repetitive % | agree % | divergence (words) | pairs | canary identical % | n |
|---|---|---|---|---|---|---|---|---|---|
| validate | U=450 | all | 100.0 | 0.1 | — | — | 0 | 100.0 (21) | 755 |
| validate | U=450 | chat | 100.0 | 0.2 | — | — | 0 | — | 481 |
| validate | U=450 | code | 100.0 | 0.0 | — | — | 0 | — | 123 |
| validate | U=450 | rag | 100.0 | 0.0 | — | — | 0 | — | 151 |
| validate | U=900 | all | 100.0 | 0.3 | — | — | 0 | 100.0 (21) | 1570 |
| validate | U=900 | chat | 100.0 | 0.5 | — | — | 0 | — | 991 |
| validate | U=900 | code | 100.0 | 0.0 | — | — | 0 | — | 261 |
| validate | U=900 | rag | 100.0 | 0.0 | — | — | 0 | — | 318 |
| validate | U=1350 | all | 100.0 | 0.4 | — | — | 0 | 100.0 (21) | 2337 |
| validate | U=1350 | chat | 100.0 | 0.6 | — | — | 0 | — | 1463 |
| validate | U=1350 | code | 100.0 | 0.0 | — | — | 0 | — | 374 |
| validate | U=1350 | rag | 100.0 | 0.0 | — | — | 0 | — | 500 |

No reference given (`--reference <variant or level>`): agreement not computed.
Metrics: src/quality/domain/load_checks.py · docs/ops/quality-pack.md

# Load-test answers — 20261011-1753_session8b_validate-u-vllm

| config | level | class | valid % | repetitive % | agree % | divergence (words) | pairs | canary identical % | n |
|---|---|---|---|---|---|---|---|---|---|
| validate | U=150 | all | 99.7 | 0.0 | — | — | 0 | 100.0 (20) | 296 |
| validate | U=150 | chat | 99.5 | 0.0 | — | — | 0 | — | 187 |
| validate | U=150 | code | 100.0 | 0.0 | — | — | 0 | — | 44 |
| validate | U=150 | rag | 100.0 | 0.0 | — | — | 0 | — | 65 |
| validate | U=225 | all | 100.0 | 0.0 | — | — | 0 | 100.0 (21) | 360 |
| validate | U=225 | chat | 100.0 | 0.0 | — | — | 0 | — | 211 |
| validate | U=225 | code | 100.0 | 0.0 | — | — | 0 | — | 66 |
| validate | U=225 | rag | 100.0 | 0.0 | — | — | 0 | — | 83 |
| validate | U=300 | all | 100.0 | 0.4 | — | — | 0 | 100.0 (21) | 525 |
| validate | U=300 | chat | 100.0 | 0.6 | — | — | 0 | — | 322 |
| validate | U=300 | code | 100.0 | 0.0 | — | — | 0 | — | 88 |
| validate | U=300 | rag | 100.0 | 0.0 | — | — | 0 | — | 115 |
| validate | U=600 | all | 100.0 | 0.1 | — | — | 0 | 100.0 (20) | 1006 |
| validate | U=600 | chat | 100.0 | 0.2 | — | — | 0 | — | 625 |
| validate | U=600 | code | 100.0 | 0.0 | — | — | 0 | — | 174 |
| validate | U=600 | rag | 100.0 | 0.0 | — | — | 0 | — | 207 |
| validate | U=750 | all | 100.0 | 0.2 | — | — | 0 | 100.0 (19) | 1278 |
| validate | U=750 | chat | 100.0 | 0.3 | — | — | 0 | — | 784 |
| validate | U=750 | code | 100.0 | 0.0 | — | — | 0 | — | 219 |
| validate | U=750 | rag | 100.0 | 0.0 | — | — | 0 | — | 275 |
| validate | U=900 | all | 100.0 | 0.3 | — | — | 0 | 100.0 (17) | 1490 |
| validate | U=900 | chat | 100.0 | 0.5 | — | — | 0 | — | 928 |
| validate | U=900 | code | 100.0 | 0.0 | — | — | 0 | — | 252 |
| validate | U=900 | rag | 100.0 | 0.0 | — | — | 0 | — | 310 |

No reference given (`--reference <variant or level>`): agreement not computed.
Metrics: src/quality/domain/load_checks.py · docs/ops/quality-pack.md

# Load-test answers — 20261014-1549-18k_session18k_four-l4-pd

| config | level | class | valid % | repetitive % | agree % | divergence (words) | pairs | canary identical % | n |
|---|---|---|---|---|---|---|---|---|---|
| validate | U=1 | all | 0.0 | 0.0 | — | — | 0 | 0.0 (21) | 1 |
| validate | U=1500 | all | 8.9 | 0.0 | — | — | 0 | 14.3 (21) | 2653 |
| validate | U=1500 | chat | 9.2 | 0.1 | — | — | 0 | — | 1336 |
| validate | U=1500 | code | 8.4 | 0.0 | — | — | 0 | — | 582 |
| validate | U=1500 | rag | 8.6 | 0.0 | — | — | 0 | — | 735 |

No reference given (`--reference <variant or level>`): agreement not computed.
Metrics: src/quality/domain/load_checks.py · docs/ops/quality-pack.md

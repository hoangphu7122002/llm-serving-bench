# Load-test answers — 20261014-1549-18i_session18i_four-l4-length-sticky

| config | level | class | valid % | repetitive % | agree % | divergence (words) | pairs | canary identical % | n |
|---|---|---|---|---|---|---|---|---|---|
| validate | U=1 | all | 0.0 | 0.0 | — | — | 0 | 100.0 (21) | 1 |
| validate | U=1500 | all | 99.6 | 0.3 | — | — | 0 | 38.1 (21) | 2655 |
| validate | U=1500 | chat | 99.4 | 0.5 | — | — | 0 | — | 1652 |
| validate | U=1500 | code | 100.0 | 0.0 | — | — | 0 | — | 452 |
| validate | U=1500 | rag | 99.8 | 0.0 | — | — | 0 | — | 551 |

No reference given (`--reference <variant or level>`): agreement not computed.
Metrics: src/quality/domain/load_checks.py · docs/ops/quality-pack.md

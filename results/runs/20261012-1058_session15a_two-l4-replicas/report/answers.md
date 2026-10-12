# Load-test answers — 20261012-1058_session15a_two-l4-replicas

| config | level | class | valid % | repetitive % | agree % | divergence (words) | pairs | canary identical % | n |
|---|---|---|---|---|---|---|---|---|---|
| validate | rep1_U=400 | all | 99.5 | 0.0 | — | — | 0 | 35.0 (20) | 760 |
| validate | rep1_U=400 | chat | 99.1 | 0.0 | — | — | 0 | — | 439 |
| validate | rep1_U=400 | code | 100.0 | 0.0 | — | — | 0 | — | 149 |
| validate | rep1_U=400 | rag | 100.0 | 0.0 | — | — | 0 | — | 172 |
| validate | rep1_U=520 | all | 99.2 | 0.2 | — | — | 0 | 70.0 (20) | 920 |
| validate | rep1_U=520 | chat | 98.7 | 0.4 | — | — | 0 | — | 548 |
| validate | rep1_U=520 | code | 100.0 | 0.0 | — | — | 0 | — | 181 |
| validate | rep1_U=520 | rag | 100.0 | 0.0 | — | — | 0 | — | 191 |
| validate | rep1_U=800 | all | 99.4 | 0.1 | — | — | 0 | 57.1 (21) | 1390 |
| validate | rep1_U=800 | chat | 98.9 | 0.1 | — | — | 0 | — | 819 |
| validate | rep1_U=800 | code | 100.0 | 0.0 | — | — | 0 | — | 273 |
| validate | rep1_U=800 | rag | 100.0 | 0.0 | — | — | 0 | — | 298 |

No reference given (`--reference <variant or level>`): agreement not computed.
Metrics: src/quality/domain/load_checks.py · docs/ops/quality-pack.md

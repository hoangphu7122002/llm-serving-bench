# Load-test answers — 20261016-1738_session27d_one-l4-vlm-seeds-sglang

| config | level | class | valid % | repetitive % | agree % | divergence (words) | pairs | canary identical % | n |
|---|---|---|---|---|---|---|---|---|---|
| validate | rep1_U=350 | all | 99.3 | 1.5 | — | — | 0 | 60.0 (20) | 614 |
| validate | rep1_U=350 | vlm | 99.3 | 1.5 | — | — | 0 | — | 614 |
| validate | rep2_U=350 | all | 98.8 | 0.9 | — | — | 0 | 35.0 (20) | 650 |
| validate | rep2_U=350 | vlm | 98.8 | 0.9 | — | — | 0 | — | 650 |
| validate | rep3_U=350 | all | 99.5 | 1.6 | — | — | 0 | 35.0 (20) | 574 |
| validate | rep3_U=350 | vlm | 99.5 | 1.6 | — | — | 0 | — | 574 |

No reference given (`--reference <variant or level>`): agreement not computed.
Metrics: src/quality/domain/load_checks.py · docs/ops/quality-pack.md

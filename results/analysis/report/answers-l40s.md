# Load-test answers — l40s

| config | level | class | valid % | repetitive % | agree % | divergence (words) | pairs | canary identical % | n |
|---|---|---|---|---|---|---|---|---|---|
| sglang-chunk256 | U=450 | all | 99.7 | 0.4 | ref | ref | — | 71.4 (21) | 756 |
| sglang-chunk256 | U=450 | chat | 99.6 | 0.6 | ref | ref | — | — | 482 |
| sglang-chunk256 | U=450 | code | 100.0 | 0.0 | ref | ref | — | — | 123 |
| sglang-chunk256 | U=450 | rag | 100.0 | 0.0 | ref | ref | — | — | 151 |
| sglang-chunk256 | U=900 | all | 99.7 | 0.2 | ref | ref | — | 61.9 (21) | 1571 |
| sglang-chunk256 | U=900 | chat | 99.5 | 0.3 | ref | ref | — | — | 992 |
| sglang-chunk256 | U=900 | code | 100.0 | 0.0 | ref | ref | — | — | 261 |
| sglang-chunk256 | U=900 | rag | 100.0 | 0.0 | ref | ref | — | — | 318 |
| sglang-default | U=450 | all | 99.6 | 0.0 | 60.6 | 8 | 597 | 57.1 (21) | 755 |
| sglang-default | U=450 | chat | 99.6 | 0.0 | 45.1 | 9 | 324 | — | 481 |
| sglang-default | U=450 | code | 99.2 | 0.0 | 82.0 | 4 | 122 | — | 123 |
| sglang-default | U=450 | rag | 100.0 | 0.0 | 76.8 | 9 | 151 | — | 151 |
| sglang-default | U=900 | all | 99.6 | 0.4 | 57.5 | 7 | 1215 | 42.9 (21) | 1571 |
| sglang-default | U=900 | chat | 99.4 | 0.7 | 39.2 | 8 | 637 | — | 992 |
| sglang-default | U=900 | code | 99.6 | 0.0 | 75.8 | 4 | 260 | — | 261 |
| sglang-default | U=900 | rag | 100.0 | 0.0 | 79.2 | 9 | 318 | — | 318 |
| vllm-triton256 | U=450 | all | 100.0 | 0.1 | 53.4 | 7 | 584 | 100.0 (21) | 755 |
| vllm-triton256 | U=450 | chat | 100.0 | 0.2 | 35.8 | 7 | 310 | — | 481 |
| vllm-triton256 | U=450 | code | 100.0 | 0.0 | 74.0 | 4 | 123 | — | 123 |
| vllm-triton256 | U=450 | rag | 100.0 | 0.0 | 72.8 | 9 | 151 | — | 151 |
| vllm-triton256 | U=900 | all | 100.0 | 0.3 | 53.1 | 6 | 1195 | 100.0 (21) | 1570 |
| vllm-triton256 | U=900 | chat | 100.0 | 0.5 | 34.6 | 6 | 616 | — | 991 |
| vllm-triton256 | U=900 | code | 100.0 | 0.0 | 73.6 | 4 | 261 | — | 261 |
| vllm-triton256 | U=900 | rag | 100.0 | 0.0 | 72.0 | 8 | 318 | — | 318 |

Reference: `sglang-chunk256` (agree % = ROUGE-L >= 0.8 on the same prompt_sha).
Metrics: src/quality/domain/load_checks.py · docs/ops/quality-pack.md

# Load-test answers — l4

| config | level | class | valid % | repetitive % | agree % | divergence (words) | pairs | canary identical % | n |
|---|---|---|---|---|---|---|---|---|---|
| sglang-chunk256 | U=150 | all | 98.3 | 0.7 | ref | ref | — | 47.6 (21) | 296 |
| sglang-chunk256 | U=150 | chat | 97.9 | 1.1 | ref | ref | — | — | 187 |
| sglang-chunk256 | U=150 | code | 97.7 | 0.0 | ref | ref | — | — | 44 |
| sglang-chunk256 | U=150 | rag | 100.0 | 0.0 | ref | ref | — | — | 65 |
| sglang-chunk256 | U=225 | all | 100.0 | 0.3 | ref | ref | — | 85.7 (21) | 360 |
| sglang-chunk256 | U=225 | chat | 100.0 | 0.5 | ref | ref | — | — | 211 |
| sglang-chunk256 | U=225 | code | 100.0 | 0.0 | ref | ref | — | — | 66 |
| sglang-chunk256 | U=225 | rag | 100.0 | 0.0 | ref | ref | — | — | 83 |
| sglang-chunk256 | U=600 | all | 99.9 | 0.9 | ref | ref | — | 35.0 (20) | 999 |
| sglang-chunk256 | U=600 | chat | 99.8 | 1.4 | ref | ref | — | — | 621 |
| sglang-chunk256 | U=600 | code | 100.0 | 0.0 | ref | ref | — | — | 173 |
| sglang-chunk256 | U=600 | rag | 100.0 | 0.0 | ref | ref | — | — | 205 |
| sglang-chunk256 | U=750 | all | 99.4 | 0.3 | ref | ref | — | 61.1 (18) | 1251 |
| sglang-chunk256 | U=750 | chat | 99.2 | 0.5 | ref | ref | — | — | 761 |
| sglang-chunk256 | U=750 | code | 99.5 | 0.0 | ref | ref | — | — | 217 |
| sglang-chunk256 | U=750 | rag | 100.0 | 0.0 | ref | ref | — | — | 273 |
| sglang-chunk256 | U=900 | all | 99.6 | 0.2 | ref | ref | — | 46.2 (13) | 1374 |
| sglang-chunk256 | U=900 | chat | 99.3 | 0.4 | ref | ref | — | — | 849 |
| sglang-chunk256 | U=900 | code | 100.0 | 0.0 | ref | ref | — | — | 232 |
| sglang-chunk256 | U=900 | rag | 100.0 | 0.0 | ref | ref | — | — | 293 |
| vllm-triton256 | U=150 | all | 99.7 | 0.0 | 52.4 | 7 | 225 | 100.0 (20) | 296 |
| vllm-triton256 | U=150 | chat | 99.5 | 0.0 | 35.3 | 7 | 116 | — | 187 |
| vllm-triton256 | U=150 | code | 100.0 | 0.0 | 63.6 | 3 | 44 | — | 44 |
| vllm-triton256 | U=150 | rag | 100.0 | 0.0 | 75.4 | 8 | 65 | — | 65 |
| vllm-triton256 | U=225 | all | 100.0 | 0.0 | 52.4 | 6 | 294 | 100.0 (21) | 360 |
| vllm-triton256 | U=225 | chat | 100.0 | 0.0 | 31.7 | 6 | 145 | — | 211 |
| vllm-triton256 | U=225 | code | 100.0 | 0.0 | 74.2 | 4 | 66 | — | 66 |
| vllm-triton256 | U=225 | rag | 100.0 | 0.0 | 71.1 | 8 | 83 | — | 83 |
| vllm-triton256 | U=600 | all | 100.0 | 0.1 | 53.3 | 6 | 792 | 100.0 (20) | 1006 |
| vllm-triton256 | U=600 | chat | 100.0 | 0.2 | 34.8 | 6 | 411 | — | 625 |
| vllm-triton256 | U=600 | code | 100.0 | 0.0 | 77.0 | 4 | 174 | — | 174 |
| vllm-triton256 | U=600 | rag | 100.0 | 0.0 | 70.0 | 9 | 207 | — | 207 |
| vllm-triton256 | U=750 | all | 100.0 | 0.2 | 54.6 | 7 | 1003 | 100.0 (19) | 1278 |
| vllm-triton256 | U=750 | chat | 100.0 | 0.3 | 36.7 | 7 | 510 | — | 784 |
| vllm-triton256 | U=750 | code | 100.0 | 0.0 | 74.3 | 4 | 218 | — | 219 |
| vllm-triton256 | U=750 | rag | 100.0 | 0.0 | 72.4 | 9 | 275 | — | 275 |
| vllm-triton256 | U=900 | all | 100.0 | 0.3 | 52.8 | 6 | 1136 | 100.0 (17) | 1490 |
| vllm-triton256 | U=900 | chat | 100.0 | 0.5 | 36.4 | 7 | 590 | — | 928 |
| vllm-triton256 | U=900 | code | 100.0 | 0.0 | 75.3 | 4 | 243 | — | 252 |
| vllm-triton256 | U=900 | rag | 100.0 | 0.0 | 66.7 | 8 | 303 | — | 310 |

Reference: `sglang-chunk256` (agree % = ROUGE-L >= 0.8 on the same prompt_sha).
Metrics: src/quality/domain/load_checks.py · docs/ops/quality-pack.md

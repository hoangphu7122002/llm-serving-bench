# SLO attainment of every measured load level

Legend. Tiers (config/slo.yaml): strict TTFT 0.5 s / TPOT 30 ms, standard 1 s / 50 ms, relaxed 2 s / 100 ms (rag, code: TTFT x2).
Attainment = share of ALL requests (failures count as misses) meeting both limits of the tier; every cell shows its real score.
Pass rule (repo capacity-edge rule): pass_ratio 0.90; 1 seed -> mean >= 0.90; 3 seeds -> mean - sd >= 0.90 (sample sd, n - 1).
Multi-seed cells are mean ± sd; n req = mean over seeds, n failed = sum, lag p99 = max over seeds; '-' = not recorded by that harness version (or seed id unknown).
Source: levels/*.json of each run (no parquet needed); session = id of results/runs/<ts>_session<id>_<plan>; 'N/dir' = sub-run of session N.

| session | GPUs | config | U | seeds | strict | standard | relaxed | pass S/T/R | n req | n failed | lag p99 ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 3/capacity-baseline | 1xL4 | sglang; bf16 | 1 | - | 0.137 | 0.961 | 1.000 | n y y | 51 | 0 | - |
| 3/capacity-baseline | 1xL4 | sglang; bf16 | 2 | - | 0.091 | 0.945 | 0.991 | n y y | 110 | 0 | - |
| 3/capacity-baseline | 1xL4 | sglang; bf16 | 3 | - | 0.071 | 0.917 | 0.994 | n y y | 168 | 0 | - |
| 3/capacity-baseline | 1xL4 | sglang; bf16 | 4 | - | 0.057 | 0.789 | 0.981 | n n y | 209 | 0 | - |
| 3/capacity-baseline | 1xL4 | sglang; bf16 | 8 | - | 0.052 | 0.532 | 0.964 | n n y | 308 | 0 | - |
| 3/capacity-baseline | 1xL4 | sglang; bf16 | 10 | - | 0.035 | 0.415 | 0.971 | n n y | 311 | 0 | - |
| 3/capacity-baseline | 1xL4 | sglang; bf16 | 11 | - | 0.045 | 0.357 | 0.942 | n n y | 311 | 0 | - |
| 3/capacity-baseline | 1xL4 | sglang; bf16 | 12 | - | 0.045 | 0.266 | 0.849 | n n n | 312 | 0 | - |
| 3/capacity-baseline | 1xL4 | sglang; bf16 | 16 | - | 0.051 | 0.184 | 0.791 | n n n | 316 | 0 | - |
| 3/capacity-best | 1xL4 | sglang; bf16, flashinfer, mixed | 1 | - | 0.137 | 0.961 | 1.000 | n y y | 51 | 0 | - |
| 3/capacity-best | 1xL4 | sglang; bf16, flashinfer, mixed | 2 | - | 0.097 | 0.965 | 1.000 | n y y | 113 | 0 | - |
| 3/capacity-best | 1xL4 | sglang; bf16, flashinfer, mixed | 3 | - | 0.080 | 0.926 | 1.000 | n y y | 176 | 0 | - |
| 3/capacity-best | 1xL4 | sglang; bf16, flashinfer, mixed | 4 | - | 0.056 | 0.841 | 0.977 | n n y | 214 | 0 | - |
| 3/capacity-best | 1xL4 | sglang; bf16, flashinfer, mixed | 8 | - | 0.055 | 0.614 | 0.987 | n n y | 308 | 0 | - |
| 3/capacity-best | 1xL4 | sglang; bf16, flashinfer, mixed | 12 | - | 0.042 | 0.385 | 0.907 | n n y | 312 | 0 | - |
| 3/capacity-best | 1xL4 | sglang; bf16, flashinfer, mixed | 13 | - | 0.042 | 0.329 | 0.866 | n n n | 313 | 0 | - |
| 3/capacity-best | 1xL4 | sglang; bf16, flashinfer, mixed | 14 | - | 0.038 | 0.271 | 0.847 | n n n | 314 | 0 | - |
| 3/capacity-best | 1xL4 | sglang; bf16, flashinfer, mixed | 16 | - | 0.051 | 0.206 | 0.839 | n n n | 316 | 0 | - |
| 3 | 1xL4 | sglang; bf16, flashinfer, mixed | 214 | - | 0.049 | 0.416 | 0.806 | n n n | 819 | 0 | - |
| 4g | 1xL4 | sglang; fp8, kv fp8, chunk 1024, flashinfer, mixed | 450 | - | 0.498 | 0.818 | 0.931 | n n y | 741 | 0 | - |
| 27a | 1xL4 | sglang; fp8, kv fp8, chunk 2048, flashinfer, mixed, model qwen3-vl-4b-fp8 | 50 | - | 0.989 | 0.989 | 1.000 | y y y | 92 | 0 | 3.8 |
| 27a | 1xL4 | sglang; fp8, kv fp8, chunk 2048, flashinfer, mixed, model qwen3-vl-4b-fp8 | 100 | - | 0.944 | 0.990 | 1.000 | y y y | 195 | 0 | 36.9 |
| 27a | 1xL4 | sglang; fp8, kv fp8, chunk 2048, flashinfer, mixed, model qwen3-vl-4b-fp8 | 200 | - | 0.330 | 0.995 | 1.000 | n y y | 388 | 0 | 55.3 |
| 27a | 1xL4 | sglang; fp8, kv fp8, chunk 2048, flashinfer, mixed, model qwen3-vl-4b-fp8 | 300 | - | 0.062 | 0.996 | 0.998 | n y y | 520 | 0 | 59.9 |
| 27c | 1xL4 | sglang; fp8, kv fp8, chunk 2048, flashinfer, mixed, model qwen3-vl-4b-fp8 | 300 | - | 0.125 | 0.996 | 0.998 | n y y | 520 | 0 | 30.7 |
| 27c | 1xL4 | sglang; fp8, kv fp8, chunk 2048, flashinfer, mixed, model qwen3-vl-4b-fp8 | 350 | - | 0.059 | 0.958 | 0.998 | n y y | 594 | 0 | 33.8 |
| 27d | 1xL4 | sglang; fp8, kv fp8, chunk 2048, flashinfer, mixed, model qwen3-vl-4b-fp8 | 350 | 1,2,3 | 0.042 ± 0.023 | 0.971 ± 0.038 | 0.998 ± 0.002 | n y y | 585 | 1 | 64.1 |
| 27a | 1xL4 | sglang; fp8, kv fp8, chunk 2048, flashinfer, mixed, model qwen3-vl-4b-fp8 | 400 | - | 0.006 | 0.648 | 0.996 | n n y | 707 | 0 | 61.4 |
| 27c | 1xL4 | sglang; fp8, kv fp8, chunk 2048, flashinfer, mixed, model qwen3-vl-4b-fp8 | 400 | - | 0.013 | 0.756 | 0.996 | n n y | 709 | 1 | 32.6 |
| 8a | 1xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed | 150 | - | 0.752 | 0.898 | 0.952 | n n y | 294 | 0 | - |
| 24a | 1xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed | 225 | 1,2,3 | 0.647 ± 0.008 | 0.906 ± 0.017 | 0.986 ± 0.012 | n n y | 373 | 0 | 6.8 |
| 8a | 1xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed | 225 | - | 0.717 | 0.956 | 1.000 | n y y | 343 | 0 | - |
| 12a | 1xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed | 260 | 1,2,3 | 0.599 ± 0.009 | 0.886 ± 0.021 | 0.973 ± 0.020 | n n y | 468 | 1 | 15.2 |
| 4e | 1xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed | 300 | - | 0.587 | 0.860 | 0.931 | n n y | 523 | 0 | - |
| 4e | 1xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed | 450 | - | 0.459 | 0.842 | 0.982 | n n y | 710 | 0 | - |
| 12a | 1xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed | 560 | 1,2,3 | 0.186 ± 0.056 | 0.506 ± 0.149 | 0.804 ± 0.125 | n n n | 962 | 0 | 35.1 |
| 8a | 1xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed | 600 | - | 0.198 | 0.521 | 0.872 | n n n | 943 | 0 | - |
| 8a | 1xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed | 750 | - | 0.045 | 0.140 | 0.327 | n n n | 1188 | 0 | - |
| 8a | 1xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed | 900 | - | 0.001 | 0.009 | 0.042 | n n n | 1305 | 0 | - |
| 25a | 1xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, + embedding sidecar 0.2/s | 225 | 1,2,3 | 0.631 ± 0.022 | 0.904 ± 0.020 | 0.982 ± 0.017 | n n y | 373 | 0 | 9.3 |
| 25c | 1xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, + embedding sidecar 0.2/s, + vlm sidecar 0.05/s | 225 | 1,2,3 | 0.246 ± 0.004 | 0.508 ± 0.028 | 0.844 ± 0.042 | n n n | 371 | 0 | 5.7 |
| 25g | 1xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, + embedding sidecar 1.0/s | 225 | 1 | 0.621 | 0.870 | 0.962 | n n y | 422 | 0 | 10.0 |
| 25e | 1xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, + embedding sidecar 2.0/s | 225 | 1 | 0.581 | 0.858 | 0.955 | n n y | 422 | 0 | 7.5 |
| 25b | 1xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, + embedding sidecar 20.0/s | 225 | 1 | 0.086 | 0.462 | 0.816 | n n n | 418 | 1 | 11.2 |
| 6b | 1xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, LoRA n1 r16 zipf slots 2 | 450 | - | 0.293 | 0.650 | 0.877 | n n n | 741 | 0 | - |
| 13a | 1xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, LoRA n16 r16 zipf slots 8 | 150 | - | 0.674 | 0.870 | 0.950 | n n y | 301 | 0 | 2.2 |
| 13a | 1xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, LoRA n16 r16 zipf slots 8 | 225 | - | 0.665 | 0.925 | 1.000 | n y y | 346 | 0 | 2.2 |
| 13a | 1xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, LoRA n16 r16 zipf slots 8 | 300 | - | 0.483 | 0.795 | 0.974 | n n y | 503 | 0 | 10.1 |
| 6c | 1xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, LoRA n16 r16 zipf slots 8 | 450 | - | 0.281 | 0.637 | 0.872 | n n n | 741 | 0 | - |
| 6g | 1xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, LoRA n16 r16 zipf slots 8, lora-backend triton | 450 | - | 0.271 | 0.621 | 0.845 | n n n | 741 | 0 | - |
| 13b | 1xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, LoRA n16 r64 zipf slots 8 | 150 | - | 0.620 | 0.847 | 0.933 | n n y | 300 | 0 | 4.3 |
| 13b | 1xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, LoRA n16 r64 zipf slots 8 | 225 | - | 0.584 | 0.882 | 0.997 | n n y | 346 | 0 | 4.5 |
| 6e | 1xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, LoRA n16 r64 zipf slots 8 | 450 | - | 0.229 | 0.563 | 0.827 | n n n | 739 | 0 | - |
| 13d | 1xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, LoRA n64 r16 uniform slots 16 | 225 | - | 0.548 | 0.817 | 0.919 | n n y | 383 | 0 | 3.4 |
| 13c | 1xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, LoRA n64 r16 uniform slots 8 | 150 | - | 0.660 | 0.879 | 0.951 | n n y | 306 | 1 | 2.2 |
| 13c | 1xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, LoRA n64 r16 uniform slots 8 | 225 | - | 0.597 | 0.876 | 0.984 | n n y | 372 | 0 | 3.3 |
| 6f | 1xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, LoRA n64 r16 uniform slots 8 | 450 | - | 0.223 | 0.560 | 0.818 | n n n | 762 | 0 | - |
| 6d | 1xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, LoRA n64 r16 zipf slots 8 | 450 | - | 0.258 | 0.644 | 0.858 | n n n | 741 | 0 | - |
| 4h | 1xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, compile | 450 | - | 0.414 | 0.746 | 0.904 | n n y | 739 | 0 | - |
| 26a | 1xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, model qwen3-vl-4b-fp8 | 225 | 1,2,3 | 0.370 ± 0.055 | 0.664 ± 0.069 | 0.916 ± 0.022 | n n n | 372 | 0 | 4.4 |
| 4i | 1xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, schedule lpm | 450 | - | 0.407 | 0.785 | 0.918 | n n y | 740 | 0 | - |
| 4f | 1xL4 | sglang; fp8, kv fp8, chunk 512, flashinfer, mixed | 450 | - | 0.462 | 0.799 | 0.934 | n n y | 742 | 0 | - |
| 4/capacity-best | 1xL4 | sglang; fp8, kv fp8, flashinfer, mixed | 1 | - | 0.978 | 1.000 | 1.000 | y y y | 90 | 0 | - |
| 4/capacity-best | 1xL4 | sglang; fp8, kv fp8, flashinfer, mixed | 2 | - | 0.941 | 0.995 | 1.000 | y y y | 185 | 0 | - |
| 4/capacity-best | 1xL4 | sglang; fp8, kv fp8, flashinfer, mixed | 3 | - | 0.876 | 0.978 | 1.000 | n y y | 275 | 0 | - |
| 4/capacity-best | 1xL4 | sglang; fp8, kv fp8, flashinfer, mixed | 4 | - | 0.743 | 0.941 | 0.990 | n y y | 304 | 0 | - |
| 4/capacity-best | 1xL4 | sglang; fp8, kv fp8, flashinfer, mixed | 5 | - | 0.702 | 0.934 | 0.993 | n y y | 305 | 0 | - |
| 4/capacity-best | 1xL4 | sglang; fp8, kv fp8, flashinfer, mixed | 6 | - | 0.598 | 0.892 | 0.993 | n n y | 306 | 0 | - |
| 4/capacity-best | 1xL4 | sglang; fp8, kv fp8, flashinfer, mixed | 8 | - | 0.519 | 0.899 | 0.990 | n n y | 308 | 0 | - |
| 4/capacity-best | 1xL4 | sglang; fp8, kv fp8, flashinfer, mixed | 16 | - | 0.152 | 0.563 | 0.981 | n n y | 316 | 0 | - |
| 4/capacity-best | 1xL4 | sglang; fp8, kv fp8, flashinfer, mixed | 24 | - | 0.077 | 0.340 | 0.917 | n n y | 324 | 0 | - |
| 4/capacity-best | 1xL4 | sglang; fp8, kv fp8, flashinfer, mixed | 26 | - | 0.058 | 0.317 | 0.923 | n n y | 325 | 0 | - |
| 4/capacity-best | 1xL4 | sglang; fp8, kv fp8, flashinfer, mixed | 27 | - | 0.064 | 0.290 | 0.735 | n n n | 328 | 0 | - |
| 4/capacity-best | 1xL4 | sglang; fp8, kv fp8, flashinfer, mixed | 28 | - | 0.061 | 0.284 | 0.872 | n n n | 328 | 0 | - |
| 4/capacity-best | 1xL4 | sglang; fp8, kv fp8, flashinfer, mixed | 32 | - | 0.056 | 0.294 | 0.818 | n n n | 340 | 0 | - |
| 4d | 1xL4 | sglang; fp8, kv fp8, flashinfer, mixed | 300 | - | 0.632 | 0.850 | 0.922 | n n y | 525 | 0 | - |
| 4d | 1xL4 | sglang; fp8, kv fp8, flashinfer, mixed | 375 | - | 0.553 | 0.838 | 0.946 | n n y | 597 | 0 | - |
| 4d | 1xL4 | sglang; fp8, kv fp8, flashinfer, mixed | 450 | - | 0.499 | 0.817 | 0.951 | n n y | 711 | 0 | - |
| 4 | 1xL4 | sglang; fp8, kv fp8, flashinfer, mixed | 498 | - | 0.406 | 0.757 | 0.911 | n n y | 1197 | 0 | - |
| 4/cache-on | 1xL4 | sglang; fp8, kv fp8, flashinfer, mixed, cache-report | 498 | - | 0.393 | 0.777 | 0.932 | n n y | 826 | 0 | - |
| 4/cache-hicache | 1xL4 | sglang; fp8, kv fp8, flashinfer, mixed, cache-report, hicache | 498 | - | 0.414 | 0.782 | 0.939 | n n y | 826 | 0 | - |
| 4/cache-off | 1xL4 | sglang; fp8, kv fp8, flashinfer, mixed, cache-report, radix off | 498 | - | 0.327 | 0.695 | 0.912 | n n y | 826 | 0 | - |
| 19b | 1xL4 | trtllm; fp8 | 260 | 1 | 0.373 | 0.667 | 0.929 | n n y | 523 | 0 | 5.1 |
| 19b | 1xL4 | trtllm; fp8 | 320 | 1 | 0.317 | 0.672 | 0.907 | n n y | 615 | 0 | 9.5 |
| 27b | 1xL4 | vllm; fp8, budget 2048, linear triton, model qwen3-vl-4b-fp8 | 50 | - | 1.000 | 1.000 | 1.000 | y y y | 91 | 0 | 4.4 |
| 27b | 1xL4 | vllm; fp8, budget 2048, linear triton, model qwen3-vl-4b-fp8 | 100 | - | 0.903 | 1.000 | 1.000 | y y y | 195 | 0 | 35.6 |
| 27b | 1xL4 | vllm; fp8, budget 2048, linear triton, model qwen3-vl-4b-fp8 | 200 | - | 0.235 | 1.000 | 1.000 | n y y | 388 | 0 | 55.0 |
| 27b | 1xL4 | vllm; fp8, budget 2048, linear triton, model qwen3-vl-4b-fp8 | 300 | - | 0.042 | 1.000 | 1.000 | n y y | 520 | 0 | 60.0 |
| 27e | 1xL4 | vllm; fp8, budget 2048, linear triton, model qwen3-vl-4b-fp8 | 300 | 1,2,3 | 0.096 ± 0.043 | 1.000 ± 0.000 | 1.000 ± 0.000 | n y y | 495 | 0 | 60.2 |
| 27b | 1xL4 | vllm; fp8, budget 2048, linear triton, model qwen3-vl-4b-fp8 | 400 | - | 0.006 | 0.719 | 0.999 | n n y | 707 | 1 | 63.3 |
| 7a | 1xL4 | vllm; fp8, budget 256 | 450 | - | 0.316 | 0.607 | 0.859 | n n n | 737 | 0 | - |
| 8b | 1xL4 | vllm; fp8, budget 256, linear triton | 150 | - | 0.724 | 0.901 | 0.949 | n y y | 294 | 0 | - |
| 8b | 1xL4 | vllm; fp8, budget 256, linear triton | 225 | - | 0.665 | 0.953 | 1.000 | n y y | 343 | 0 | - |
| 8b | 1xL4 | vllm; fp8, budget 256, linear triton | 300 | - | 0.575 | 0.912 | 0.988 | n y y | 501 | 0 | - |
| 12b | 1xL4 | vllm; fp8, budget 256, linear triton | 320 | 1,2,3 | 0.535 ± 0.069 | 0.861 ± 0.045 | 0.961 ± 0.039 | n n y | 549 | 0 | 22.2 |
| 7b | 1xL4 | vllm; fp8, budget 256, linear triton | 450 | - | 0.435 | 0.825 | 0.915 | n n y | 741 | 0 | - |
| 8b | 1xL4 | vllm; fp8, budget 256, linear triton | 600 | - | 0.229 | 0.706 | 0.935 | n n y | 950 | 0 | - |
| 12b | 1xL4 | vllm; fp8, budget 256, linear triton | 615 | 1,2,3 | 0.169 ± 0.085 | 0.565 ± 0.144 | 0.802 ± 0.101 | n n n | 1020 | 0 | 40.7 |
| 8b | 1xL4 | vllm; fp8, budget 256, linear triton | 750 | - | 0.092 | 0.367 | 0.574 | n n n | 1215 | 0 | - |
| 8b | 1xL4 | vllm; fp8, budget 256, linear triton | 900 | - | 0.006 | 0.037 | 0.111 | n n n | 1421 | 0 | - |
| 14b | 1xL4 | vllm; fp8, budget 256, linear triton, LoRA n16 r16 zipf slots 8 | 225 | - | 0.464 | 0.860 | 0.939 | n n y | 358 | 0 | 2.4 |
| 14b | 1xL4 | vllm; fp8, budget 256, linear triton, LoRA n16 r16 zipf slots 8 | 300 | - | 0.318 | 0.750 | 0.964 | n n y | 503 | 0 | 8.4 |
| 14b | 1xL4 | vllm; fp8, budget 256, linear triton, LoRA n16 r16 zipf slots 8 | 375 | - | 0.249 | 0.739 | 0.912 | n n y | 614 | 0 | 15.7 |
| 14b | 1xL4 | vllm; fp8, budget 256, linear triton, LoRA n16 r16 zipf slots 8 | 450 | - | 0.189 | 0.669 | 0.937 | n n y | 709 | 0 | 23.9 |
| 26c | 1xL4 | vllm; fp8, budget 256, linear triton, model qwen3-vl-4b-fp8 | 225 | 1 | 0.641 | 0.888 | 0.974 | n n y | 421 | 0 | 10.3 |
| 7c | 1xL4 | vllm; fp8, budget 512, linear triton | 450 | - | 0.422 | 0.780 | 0.934 | n n y | 740 | 0 | - |
| 9a | 1xL40S | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed | 450 | - | 0.988 | 1.000 | 1.000 | y y y | 722 | 0 | - |
| 9a | 1xL40S | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed | 900 | - | 0.956 | 0.999 | 1.000 | y y y | 1500 | 0 | - |
| 9a | 1xL40S | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed | 1350 | - | 0.886 | 0.982 | 1.000 | n y y | 2204 | 0 | - |
| 10a | 1xL40S | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed | 1434 | - | 0.696 | 0.914 | 0.990 | n y y | 2371 | 1 | 37.9 |
| 10a | 1xL40S | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed | 1518 | - | 0.617 | 0.849 | 0.964 | n n y | 2574 | 0 | 37.5 |
| 10a | 1xL40S | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed | 1687 | - | 0.473 | 0.733 | 0.918 | n n y | 2818 | 0 | 37.3 |
| 10a | 1xL40S | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed | 2025 | - | 0.000 | 0.000 | 0.000 | n n n | 3148 | 0 | 49.0 |
| 10a | 1xL40S | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed | 2700 | - | 0.000 | 0.000 | 0.000 | n n n | 3403 | 0 | 47.5 |
| 9c | 1xL40S | sglang; fp8, kv fp8, flashinfer, mixed | 450 | - | 0.989 | 1.000 | 1.000 | y y y | 721 | 0 | - |
| 9c | 1xL40S | sglang; fp8, kv fp8, flashinfer, mixed | 900 | - | 0.973 | 0.991 | 0.999 | y y y | 1500 | 0 | - |
| 9b | 1xL40S | vllm; fp8, budget 256, linear triton | 450 | - | 0.983 | 1.000 | 1.000 | y y y | 721 | 0 | - |
| 9b | 1xL40S | vllm; fp8, budget 256, linear triton | 900 | - | 0.945 | 0.998 | 1.000 | y y y | 1499 | 0 | - |
| 9b | 1xL40S | vllm; fp8, budget 256, linear triton | 1350 | - | 0.881 | 0.985 | 1.000 | n y y | 2203 | 0 | - |
| 10b | 1xL40S | vllm; fp8, budget 256, linear triton | 1518 | - | 0.801 | 0.959 | 0.998 | n y y | 2579 | 0 | 29.1 |
| 10b | 1xL40S | vllm; fp8, budget 256, linear triton | 1602 | - | 0.773 | 0.934 | 0.991 | n y y | 2659 | 0 | 29.7 |
| 10b | 1xL40S | vllm; fp8, budget 256, linear triton | 1687 | - | 0.649 | 0.883 | 0.982 | n n y | 2823 | 0 | 30.3 |
| 10b | 1xL40S | vllm; fp8, budget 256, linear triton | 2025 | - | 0.428 | 0.667 | 0.896 | n n n | 3428 | 0 | 34.0 |
| 10b | 1xL40S | vllm; fp8, budget 256, linear triton | 2700 | - | 0.000 | 0.000 | 0.000 | n n n | 3794 | 1 | 41.8 |
| 16d | 2xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, PD 1 prefill + 1 decode | 400 | 1 | 0.321 | 0.569 | 0.779 | n n n | 757 | 1 | 20.4 |
| 16d | 2xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, PD 1 prefill + 1 decode | 520 | 1 | 0.117 | 0.243 | 0.393 | n n n | 875 | 0 | 27.5 |
| 16d | 2xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, PD 1 prefill + 1 decode | 800 | 1 | 0.000 | 0.000 | 0.000 | n n n | 995 | 0 | 30.0 |
| 16d | 2xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, PD 1 prefill + 1 decode | 1100 | 1 | 0.000 | 0.000 | 0.000 | n n n | 1077 | 342 | 31.4 |
| 16e | 2xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, PD 1 prefill + 1 decode (prefill chunk 2048) | 400 | 1 | 0.460 | 0.736 | 0.891 | n n n | 759 | 1 | 18.5 |
| 16e | 2xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, PD 1 prefill + 1 decode (prefill chunk 2048) | 520 | 1 | 0.360 | 0.617 | 0.833 | n n n | 885 | 0 | 24.8 |
| 16e | 2xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, PD 1 prefill + 1 decode (prefill chunk 2048) | 800 | 1 | 0.000 | 0.000 | 0.000 | n n n | 1153 | 1 | 34.1 |
| 16e | 2xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, PD 1 prefill + 1 decode (prefill chunk 2048) | 1100 | 1 | 0.000 | 0.000 | 0.000 | n n n | 1171 | 0 | 35.3 |
| 15b | 2xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, TP=2 | 400 | 1 | 0.606 | 0.880 | 0.929 | n n y | 759 | 0 | 23.7 |
| 15b | 2xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, TP=2 | 520 | 1 | 0.621 | 0.872 | 0.984 | n n y | 889 | 0 | 23.0 |
| 15b | 2xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, TP=2 | 800 | 1 | 0.284 | 0.641 | 0.881 | n n n | 1311 | 0 | 42.0 |
| 15b | 2xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, TP=2 | 1100 | 1 | 0.000 | 0.000 | 0.000 | n n n | 1581 | 0 | 47.8 |
| 23b | 2xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, TP=2, model qwen3-30b-a3b-fp8 | 1 | - | 0.000 | 0.000 | 0.000 | n n n | 0 | 0 | 1.2 |
| 23b | 2xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, TP=2, model qwen3-30b-a3b-fp8 | 160 | - | 0.421 | 0.669 | 0.890 | n n n | 290 | 0 | 2.8 |
| 15c | 2xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, replicas length-aware thr 3000 | 400 | 1 | 0.722 | 0.916 | 0.946 | n y y | 760 | 0 | 16.1 |
| 15c | 2xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, replicas length-aware thr 3000 | 520 | 1 | 0.724 | 0.951 | 0.994 | n y y | 889 | 0 | 19.0 |
| 15d | 2xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, replicas length-aware thr 3000 | 520 | 1,2,3 | 0.693 ± 0.038 | 0.931 ± 0.027 | 0.981 ± 0.022 | n y y | 875 | 0 | 25.7 |
| 15f | 2xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, replicas length-aware thr 3000 | 640 | 1,2,3 | 0.632 ± 0.056 | 0.931 ± 0.014 | 0.991 ± 0.006 | n y y | 1062 | 1 | 12.5 |
| 15c | 2xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, replicas length-aware thr 3000 | 800 | 1 | 0.502 | 0.882 | 0.977 | n n y | 1318 | 0 | 43.6 |
| 15f | 2xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, replicas length-aware thr 3000 | 800 | 1,2,3 | 0.546 ± 0.050 | 0.894 ± 0.009 | 0.981 ± 0.006 | n n y | 1311 | 0 | 16.2 |
| 15c | 2xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, replicas length-aware thr 3000 | 1100 | 1 | 0.257 | 0.709 | 0.844 | n n n | 1826 | 0 | 58.8 |
| 15e | 2xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, replicas length-aware thr 4000 | 520 | 1 | 0.587 | 0.930 | 0.985 | n y y | 884 | 0 | 25.4 |
| 15e | 2xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, replicas length-aware thr 4000 | 800 | 1 | 0.345 | 0.824 | 0.973 | n n y | 1312 | 0 | 28.8 |
| 15a | 2xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, replicas round_robin | 400 | 1 | 0.719 | 0.895 | 0.942 | n n y | 759 | 0 | 26.5 |
| 15a | 2xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, replicas round_robin | 520 | 1 | 0.677 | 0.921 | 0.981 | n y y | 885 | 0 | 19.9 |
| 15a | 2xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, replicas round_robin | 800 | 1 | 0.462 | 0.828 | 0.971 | n n y | 1318 | 0 | 27.2 |
| 18k | 4xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, PD 1 prefill + 1 decode | 1 | - | 0.000 | 0.000 | 0.000 | n n n | 0 | 0 | 2.8 |
| 18k | 4xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, PD 1 prefill + 1 decode | 1500 | - | 0.000 | 0.000 | 0.001 | n n n | 2629 | 2416 | 21.8 |
| 18i | 4xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, replicas length-aware thr 3000 | 1 | - | 0.000 | 0.000 | 0.000 | n n n | 0 | 0 | 2.7 |
| 18e | 4xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, replicas length-aware thr 3000 | 800 | - | 0.770 | 0.956 | 0.990 | n y y | 1355 | 1 | 42.6 |
| 18s | 4xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, replicas length-aware thr 3000 | 800 | - | 0.758 | 0.883 | 0.954 | n n y | 1355 | 0 | 32.7 |
| 18g | 4xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, replicas length-aware thr 3000 | 1200 | - | 0.668 | 0.925 | 0.970 | n y y | 2037 | 0 | 5.2 |
| 18m | 4xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, replicas length-aware thr 3000 | 1200 | 2,3 | 0.670 ± 0.045 | 0.923 ± 0.008 | 0.976 ± 0.003 | n y y | 1970 | 0 | 11.5 |
| 18h | 4xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, replicas length-aware thr 3000 | 1500 | - | 0.514 | 0.838 | 0.925 | n n y | 2627 | 0 | 14.3 |
| 18i | 4xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, replicas length-aware thr 3000 | 1500 | - | 0.527 | 0.834 | 0.925 | n n y | 2631 | 0 | 14.2 |
| 18n | 4xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, replicas length-aware thr 3000 | 1500 | 1 | 0.459 | 0.751 | 0.821 | n n n | 3069 | 458 | 23.1 |
| 18h | 4xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, replicas length-aware thr 3000 | 1800 | - | 0.406 | 0.844 | 0.930 | n n y | 3103 | 0 | 16.1 |
| 18h | 4xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, replicas length-aware thr 3000 | 2400 | - | 0.191 | 0.636 | 0.787 | n n n | 4072 | 1 | 30.4 |
| 18j | 4xL4 | sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, replicas length-aware thr 4000 | 1500 | 1 | 0.361 | 0.845 | 0.946 | n n y | 2505 | 0 | 15.7 |

## Cross-check

- every number quoted in notes 10 / 15 / 16 (tables listed in the script) matches the table at 3 decimals.

Same GPUs, config and U measured in more than one session (standard tier; spread = run-to-run noise):
- 1xL4 U=300 sglang; fp8, kv fp8, chunk 2048, flashinfer, mixed, model qwen3-vl-4b-fp8: 27a (1 seed) 0.996; 27c (1 seed) 0.996
- 1xL4 U=350 sglang; fp8, kv fp8, chunk 2048, flashinfer, mixed, model qwen3-vl-4b-fp8: 27c (1 seed) 0.958; 27d (3 seeds) 0.971 ± 0.038
- 1xL4 U=400 sglang; fp8, kv fp8, chunk 2048, flashinfer, mixed, model qwen3-vl-4b-fp8: 27a (1 seed) 0.648; 27c (1 seed) 0.756
- 1xL4 U=225 sglang; fp8, kv fp8, chunk 256, flashinfer, mixed: 24a (3 seeds) 0.906 ± 0.017; 8a (1 seed) 0.956
- 1xL4 U=300 vllm; fp8, budget 2048, linear triton, model qwen3-vl-4b-fp8: 27b (1 seed) 1.000; 27e (3 seeds) 1.000 ± 0.000
- 2xL4 U=520 sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, replicas length-aware thr 3000: 15c (1 seed) 0.951; 15d (3 seeds) 0.931 ± 0.027
- 2xL4 U=800 sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, replicas length-aware thr 3000: 15c (1 seed) 0.882; 15f (3 seeds) 0.894 ± 0.009
- 4xL4 U=800 sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, replicas length-aware thr 3000: 18e (1 seed) 0.956; 18s (1 seed) 0.883
- 4xL4 U=1200 sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, replicas length-aware thr 3000: 18g (1 seed) 0.925; 18m (2 seeds) 0.923 ± 0.008
- 4xL4 U=1500 sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, replicas length-aware thr 3000: 18h (1 seed) 0.838; 18i (1 seed) 0.834; 18n (1 seed) 0.751

Readings to check:
- SGLang L4 standard: 1-seed 8a U=225 0.956 (pass) and 4e U=300 0.860 (fail) put the edge between them; 12a (3 seeds) U=260 0.886 ± 0.021 fails (mean - sd = 0.865), so the 3-seed edge is below 260 (a straight line from 225 to 300 would give about 0.912).
- vLLM L4 standard: 1-seed 8b U=300 0.912 passes, 12b (3 seeds) U=320 0.861 ± 0.045 fails (per seed 0.811, 0.898, 0.872); the 1-seed baseline overstates the edge.
- 2xL4 length-aware thr 3000, U=520, same settings, seed 1: 15c standard 0.951 vs 15d 0.902 (diff -0.049); 15d 3 seeds 0.931 ± 0.027, mean - sd = 0.904 (passes). Strict: 15c 0.724 vs 15d seed 1 0.701.
- 10a U=2700 (all tiers 0.000) is flagged untrustworthy in its PARTIAL.txt (client event-loop lag max 12-15 s); 10a was stopped by hand, no confirm level.
- non-monotonic standard (1xL4; sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, LoRA n16 r16 zipf slots 8): 13a U=150 0.870 < 13a U=225 0.925 (higher load scores higher; the notes read this as noise).
- non-monotonic standard (1xL4; sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, LoRA n16 r64 zipf slots 8): 13b U=150 0.847 < 13b U=225 0.882 (higher load scores higher; the notes read this as noise).
- non-monotonic standard (1xL4; vllm; fp8, budget 256, linear triton): 8b U=150 0.901 < 8b U=225 0.953 (higher load scores higher; the notes read this as noise).
- non-monotonic standard (2xL4; sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, TP=2, model qwen3-30b-a3b-fp8): 23b U=1 0.000 < 23b U=160 0.669 (higher load scores higher; the notes read this as noise).
- non-monotonic standard (2xL4; sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, replicas length-aware thr 3000): 15c U=400 0.916 < 15c U=520 0.951 (higher load scores higher; the notes read this as noise).
- non-monotonic standard (2xL4; sglang; fp8, kv fp8, chunk 256, flashinfer, mixed, replicas round_robin): 15a U=400 0.895 < 15a U=520 0.921 (higher load scores higher; the notes read this as noise).

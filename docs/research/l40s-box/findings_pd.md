# PD disaggregation on 2x L40S (PCIe only), Qwen3-4B FP8

Research date 2026-11-26. 5 tool lookups (4 searches/fetch + 1 fetch). Gaps flagged "unverified".

## SGLang
- Flags: `--disaggregation-mode prefill|decode`, `--disaggregation-transfer-backend mooncake(default)|nixl|ascend`, `--disaggregation-ib-device`, `--base-gpu-id 1` for decode on same node; front with `sgl-router`. Source: https://docs.sglang.io/advanced_features/pd_disaggregation.html (fetched 2026-11-26)
- Docs have a same-node example (prefill GPU0, decode `--base-gpu-id 1`, nixl backend). Same source.
- Mooncake: RDMA or `mooncake_tcp`. NIXL: `pip install nixl`, UCX default (`SGLANG_DISAGGREGATION_NIXL_BACKEND`), LIBFABRIC alt. Same source.
- NVLink intra-node path needs NVLink; we have none. So PCIe box goes via UCX (cuda_ipc/cuda_copy/shm) or Mooncake TCP. Exact fallback behaviour on PCIe-only: unverified (not in docs).
- `prefill_complete` allocation policy: Mooncake only, TP/CP/PP=1, no decode radix cache. Same source.
- Silent TCP fallback risk: AMD Infera guide says TTFT 5-20x worse than RDMA; says intra-host PD "just works". https://rocm.docs.amd.com/projects/infera/en/latest/features/pd_disaggregation.html (not SGLang official; date n/a)
- Requests with >1 token without bootstrap host get HTTP 400 (must go through router). SGLang docs, above.

## vLLM
- Docs: disagg prefill tunes TTFT/ITL separately; "does not improve throughput". https://docs.vllm.ai/en/v0.23.0/features/disagg_prefill/ (2026)
- Connectors: NixlConnector (async send/recv, example `tests/v1/kv_connector/nixl_integration/run_accuracy_test.sh`), P2pNcclConnector, LMCache (not fetched; unverified details). Same page.
- P2pNccl design doc: transfers at PCIe speed, ~21 GB/s PCIe4, "usually faster than prefill". `kv_buffer_size` typically 5-10% of GPU memory; big buffer shrinks KV cache, lowers batch/throughput. https://docs.vllm.ai/en/stable/design/p2p_nccl_connector/
- Single-node PCIe known issues: none found in 5 lookups (unverified; check GitHub issues for NIXL/UCX cuda_ipc on L40S).

## KV transfer cost (computed)
- Qwen3-4B: 36 layers, 8 KV heads, head_dim 128 (from model config, my knowledge; verify).
- Bytes/token = 2 x 36 x 8 x 128 x dtype = 147,456 B (BF16 KV, 144 KiB) or 73,728 B (FP8 KV, 72 KiB).
- Prompt 1k: 151 MB BF16 / 75.5 MB FP8. 4k: 604 MB / 302 MB. 8k: 1.21 GB / 604 MB.
- At 25 GB/s (ideal): 4k BF16 = 24 ms; 4k FP8 = 12 ms; 8k BF16 = 48 ms. At realistic 10-15 GB/s (host-staged/TCP): 40-60 ms for 4k BF16.
- Compare prefill 4k tokens on 4B model on L40S: roughly 150-300 ms (estimate, ~2*4e9*4096=33 TFLOP at ~150-250 TFLOPS effective FP8/BF16 mix). Transfer ~5-30% of prefill: tolerable if real PCIe P2P; bad if TCP/staged. L40S has no P2P by default on some boards (driver/ACS) - check `nvidia-smi topo -p2p r`.

## When PD wins / loses
- DistServe: up to 4.48x more requests within latency SLO, vs colocated. https://arxiv.org/html/2401.09670v3 (OSDI 2024)
- 2026 revisit: DistServe single-GPU baseline unfair (1 GPU vs 2); benefit "not guaranteed", depends on load and KV transfer medium. https://arxiv.org/html/2601.08833 (Jan 2026)
- Practitioner: at small GPU counts rounding losses dominate; cites 20-30% drop on small/untuned workloads (secondhand, unverified). https://towardsdatascience.com/disaggregation-is-a-thousand-gpu-problem/
- Chunked prefill on colocated replicas is usual baseline for small servers. Same sources.
- Splitwise, NVIDIA Dynamo: no quantitative small-scale data found (unverified).

## Implications for our benchmark
- Expected: 2 replicas (data parallel, router) beat 1P+1D on throughput/goodput for Qwen3-4B on 2x L40S. Reasons: 4B decode is cheap, 1P+1D fixes ratio 1:1 (decode GPU or prefill GPU idles depending on ISL/OSL), plus KV transfer overhead and added per-request hop. Prefill GPU under-uses memory (no KV needed beyond transit), decode GPU holds all KV.
- PD may win only on tail latency: p99 ITL (no prefill interference) at long prompts (>=4k) and high concurrency; TTFT likely worse (+transfer +queue). Test with long ISL, short OSL vs short ISL, long OSL; sweep concurrency.
- Strong baselines: 2 replicas with chunked prefill (and prefix cache). Report goodput under SLO, not just throughput.
- Setup risks:
  - No NVLink/RDMA: Mooncake RDMA unusable; use mooncake_tcp or nixl/UCX. Verify the path actually used (UCX_LOG_LEVEL, check transport cuda_ipc vs tcp); silent TCP fallback = 5-20x TTFT.
  - Check GPU P2P support (`nvidia-smi topo -m`, p2pBandwidthLatencyTest); L40S often without P2P -> host-staged copy halves bandwidth.
  - FP8 KV halves bytes; keep identical KV dtype across all arms.
  - vLLM P2pNccl: `kv_buffer_size` eats GPU memory; set fairly vs baseline.
  - SGLang: must go via sgl-router; `--base-gpu-id 1` for decode; two processes on one node need distinct ports/bootstrap port.
  - Both SGLang/vLLM version drift: pin versions; connector APIs change fast.

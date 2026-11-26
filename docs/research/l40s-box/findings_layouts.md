# Findings: layouts on 2× L40S over PCIe (replicas vs TP=2 vs DP attention)

Written by the lead from the research agent's returned text (the agent could not write files). 4 searches, 3 fetches, 2026-11-26.

## Tensor parallel over PCIe
- vLLM docs: distributed inference is likely unnecessary when the model fits on one GPU; on GPUs without NVLink (e.g. L40S) prefer pipeline over tensor parallel. https://docs.vllm.ai/en/latest/serving/parallelism_scaling.html (fetched 2026-11-26)
- vLLM forum, 2× L40S, PCIe 4.0 x16, 35B model (2026-07-29): TP=2 beat PP=2, TPOT 82 vs 109 ms, 0.95 vs 0.72 req/s. No DP numbers. https://discuss.vllm.ai/t/performance-tuning-for-l40s-with-qwen36-35b/2848
- Estimate (not measured): Qwen3-4B, 36 layers → ~72 all-reduces per decode step at TP=2; at 50–100 µs each over PCIe that adds ~4–7 ms per step (idle TPOT on one L40S ≈ 10–12 ms, report ch04).

## P2P and custom all-reduce
- Custom all-reduce needs P2P; on PCIe it gives little or negative gain. https://discuss.vllm.ai/t/high-throughput-kernel-on-single-node/900
- Hangs on PCIe-only boxes fixed with `--disable-custom-all-reduce` and `NCCL_P2P_DISABLE=1` (a Blackwell report, not L40S).
- No official statement whether L40S does P2P over PCIe; IOMMU/ACS can break it. Check on the box: `nvidia-smi topo -p2p r`, `torch.cuda.can_device_access_peer(0, 1)`. https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/gpu_troubleshooting.html

## SGLang data-parallel attention
- SGLang guide: for GQA models such as Qwen use standard DP (replicas behind sgl-router) or TP; DP attention targets MLA / MoE models (claims up to 5× over TP there). https://docs.sglang.io/docs/advanced_features/dp_dpa_smg_guide.md
- Flag now `--attn-dp-size` (old `--enable-dp-attention` deprecated, removal after 2026-12-31); needs `tp % attn_dp == 0`; in-process `--dp-size > 1` with DPA unsupported.
- No DPA benchmark for a small dense model found.

## Replicas vs TP for small models
- No published head-to-head for a ~4B model on PCIe; only the guidance above and the 35B TP-vs-PP post.

## Implications for our benchmark (predictions, not published numbers)
- (a) 2 replicas + router: ~1.8–2.0× one GPU in users, latency as one GPU. Best expected.
- (b) TP=2: ~1.0–1.4× one GPU; run custom all-reduce on and off, record P2P status.
- (c) DP attention: ≈ (b), one data point at most.
- Ranking: (a) > (c) ≈ (b).

# Research plan: 2× L40S lab box (PCIe, shared)

**Question.** Serving Qwen3-4B (FP8 weights and KV) on 2× NVIDIA L40S 48 GB linked only by PCIe (`nvidia-smi topo`: PHB, no NVLink), with SGLang and vLLM: which multi-GPU layouts are worth measuring, what gains or losses published benchmarks and docs predict, and how to measure reliably on a box that other projects share.

Context: the report already has 1× L40S on Modal (run 10a: SGLang standard edge 1,434 users) and 1/2/4× L4 layouts (replicas + length-aware router best). Only GPU time when both cards are idle.

## Subtopics

1. **Layouts** — 2 independent replicas + router vs tensor parallel TP=2 over PCIe vs data parallel attention; for a small (4B) model. Expected: throughput / latency numbers, all-reduce cost over PCIe, P2P availability on L40S. → `findings_layouts.md`
2. **Prefill/decode disaggregation over PCIe** — SGLang PD (Mooncake / NIXL transfer backends) and vLLM (NixlConnector, P2pNcclConnector) on one node without RDMA/NVLink; KV transfer cost; when PD helps or hurts. → `findings_pd.md`
3. **Reliable benchmarking on a shared GPU box** — detecting idle GPUs (NVML utilisation, memory, process list, compute mode), detecting interference during a run, validity rules, power/clock state, cross-platform parity checks. → `findings_shared_box.md`

## Synthesis

Ranked experiment list (layout, engine, expected outcome, cost in GPU-hours, sources), plus the run-validity rules the code must enforce. These become the TDD tests of the box module.

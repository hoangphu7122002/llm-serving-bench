# 2× L40S lab box: what to measure and how (research report, 2026-11-26)

Sources: `findings_layouts.md`, `findings_pd.md`, `findings_shared_box.md` (this folder). Context: the report has 1× L40S on Modal (run 10a SGLang, standard edge 1,434 users; 10b vLLM 1,602) and 1/2/4× L4, where two replicas with a length-aware router won (two L4: 640 users standard).

## Answer

- **Worth measuring, in this order:** a parity run (1× L40S on the box against Modal), then **two replicas + length-aware router** (the L4 winner), then **TP=2** as the contrast. **PD (1 prefill + 1 decode)** last and only if the box has GPU peer-to-peer.
- For a 4B model, every source points the same way: a model that fits one GPU gains most from replicas; TP over PCIe pays an all-reduce per layer (≈72 per decode step, est. +4–7 ms on an ≈11 ms step); PD fixes a 1:1 prefill:decode ratio and adds a KV hop, so it can win only on tail inter-token latency with long prompts (layouts §1–4; pd "Implications").
- The box is shared and runs as the same Unix user as other projects, so "ours" must be decided by **process tree** (descendants of our launcher), not by user name; and a run must be **gated idle before** and **watched during** (shared_box rules 3–10).

## Ranked experiments

| # | Plan | Layout | Expected | Why / gate | GPU time |
|---|---|---|---|---|---|
| E0 | `l40s-box-check` | none (no load) | P2P yes/no, driver, versions, idle baseline (memory, clocks) | decides whether E4 runs; baseline for the idle gate | 5 min |
| E1 | `l40s-box-parity` | 1× L40S SGLang, FP8, chunk 256 | standard at U = 1,350 and 1,434 within ±0.02 of Modal (0.982 at 1,350; edge 1,434) | **gate**: no box number enters the report unless it passes (same rule as the L4 Lightning↔Modal parity, TPOT 33.6 vs 33.9 ms) | ≈ 1 h |
| E2 | `l40s-box-length` | 2 replicas, length-aware router (≥ 3,000 tokens → replica 0) | 1.8–2.0× one L40S: ≈ 2,600–2,900 users standard | the L4 winner; search from 2,700 | 2–3 h |
| E3 | `l40s-box-tp2` | 1 SGLang server, TP=2, `--enable-p2p-check` | 1.0–1.4× one L40S | the contrast the report already has on L4 (`two-l4-tp2`) | 1.5–2 h |
| E4 | `l40s-box-pd` | 1 prefill + 1 decode, mooncake_tcp (as `two-l4-pd`) | below E2 in users; maybe better p99 TPOT | only if E0 shows P2P; verify the transport actually used (silent TCP fallback = 5–20× TTFT) | ≈ 1.5 h |

Not planned: DP attention (aimed at MLA/MoE; for a dense GQA model ≈ TP), vLLM on 2× (one engine is enough to answer the layout question; vLLM parity only if E1 passes and time is left).

## Rules the code enforces (testable; thresholds in `configs/backends/l40s-box.yaml`)

1. **Idle gate (before the run):** every GPU of the box, for 30 s at 1 s samples: `utilization.gpu` ≤ 5 %, no compute apps, `memory.used` ≤ 1,024 MiB, and no hidden memory (`memory.used` − listed apps > 512 MiB). Host `loadavg` (1 min) < 50 % of cores. Not idle → wait and retry (2, 4, 8 … min) up to a deadline; never start a run on a busy box. (shared_box 3, 4, 6, 17)
2. **Interference watch (during the run):** 1 s samples of all GPUs, compute apps and load; any of these is an event:
   - a compute app whose PID is not a descendant of our launcher (`foreign_pid`) — on any GPU of the box, since a neighbour on GPU 1 still shares PCIe and host;
   - the other GPU, when we use only one, above 50 % for ≥ 10 s (`sibling_busy`);
   - host load ≥ 80 % of cores for ≥ 10 s (`host_busy`).
   Throttling stays with the existing noise gate (`measure/noise.py`). (shared_box 7, 10)
3. **Verdict:** `clean` (no event) or `interference` (≥ 1 event) in `<run>/box_guard.json`, with the events; an interfered run is never used for a report number. (shared_box 7, 17)
4. **Parity tolerance:** standard attainment within ±0.02 per level (the report's ±2 pt boundary noise), idle TPOT and prefill speed within 10 %. (shared_box 20, adjusted to our measures)

## Gaps

- ~~Whether L40S on this box does PCIe P2P is unknown until E0~~ **Answered 2026-11-27: P2P = NS (not supported)**
  (`nvidia-smi topo -p2p r`, read only). By the rule above E4 (PD) is not run; E3 (TP=2) is kept as the contrast
  but is expected at the low end (all-reduce through host memory).

## Added 2026-11-27: other engines

On Modal's L40S, SGLang (chunk 256) fails standard at U 1518 while vLLM (10b, 0.959) and TensorRT-LLM with budget 2048
(30e, 0.933) pass it (CHANGELOG Step 167). A box result with SGLang only would understate two L40S. Added, same gate
logic: E1v `l40s-box-parity-vllm` (40e, U 1350 / 1518 vs 9b / 10b), E1t `l40s-box-parity-trtllm` (40g, seed 0 at
U 1350 / 1518 vs 30e, smoke first), then E2v / E2t (40f / 40h) = the E2 length layout with that engine, search from
3000. The TRT-LLM pip wheel needs libmpi on the box (no sudo on a shared box): if missing, E1t / E2t wait.
- NVML event-reason field names were not verified from docs (404); the existing telemetry code already handles both names.
- No published replica-vs-TP numbers for a ≈4B model on PCIe; E2/E3 expectations are estimates.

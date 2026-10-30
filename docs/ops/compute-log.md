# Compute Log

One row per GPU session. Credits from the Lightning UI balance before/after.

| Date | Platform | GPU | Hours | Credits / cost | What was done |
|---|---|---|---|---|---|
| 2026-09-26 | Lightning | CPU-4 | ~1.5 | 0 (free) | S0: SSH, Docker test, SGLang install, model downloads |
| 2026-09-26 | Lightning | L4 ×4, T4 ×1 | ~0.6 | ~0.9 (est.) | S1 attempts: deep_ep, Python.h, disk-sync, archive-sync failures (note 01) |
| 2026-09-26 | Lightning | L4 | ~0.35 | ~0.55 (est.) | S1 passed: smoke test Triton backend + FlashInfer check |
| 2026-09-27 | Lightning GCP | CPU-4 | ~0.45 | ≈ 0 (see check below) | new Studio: setup SGLang + Qwen2.5-0.5B |
| 2026-09-27 | Lightning GCP | L4 | ~0.12 | ~0.09 (est.) | smoke test passed first try (note 01) |
| 2026-09-27 | Lightning GCP | CPU-4 | ~0.8 | ≈ 0 (see check below) | downloaded Qwen3-0.6B / 4B / 4B-FP8 + EAGLE3 draft, harness env, corpus v1, random LoRAs |

**Balance check 2026-09-27 18:14:** Billing shows **28.43 of 30** → 1.57 spent in total, matching the GPU sessions
(~1.54 est.). GCP CPU-4 time is therefore (almost) not billed, like the free AWS default CPU. Auto-reload is off.
| 2026-09-27 | Lightning GCP | L4 | ~0.85 | ~0.67 (est.) | GPU #1: feasibility spike (14 cases) + first g1-dev capacity run (note 03) |
| 2026-09-27 | Lightning GCP | L4 | ~0.22 | ~0.17 (est.) | spike re-run: base-4b, LoRA ×2 OK; EAGLE3 still blocked by our env bug |
| 2026-09-27 | Lightning GCP | L4 | ~1.6 | ~1.3 (est.) | GPU #2: g1-dev steady-state (0.6B: 104/136/176) + baseline 4B bf16 (0/16/30); hit 23:15 cap (note 04) |

**Storage check 2026-10-08:** balance **24.56** (5.44 spent). Since 2026-09-29 the only charge is *Teamspace daily
storage* 0.18/day (~1.8 so far): two Studios held ~65 GB (GCP ~40 GB, old AWS ~25 GB). Cleaned: AWS Studio
deleted; on GCP removed uv cache (9.2 GB), venv dir (8.7 GB, archive kept and verified), unused models (2.7 GB)
→ ~19 GB. Project key now returns 401 → `studio.py` falls back to the personal key. Runbook §6.
| 2026-10-08 | Lightning GCP + AWS | CPU | ~0.3 | ≈ 0 | storage audit + cleanup (65 → 19 GB) |
| 2026-10-08 | Lightning GCP | L4 | ~0.9 | ~0.7 (est.) | GPU #3a: record + probe 6/9 variants (assistant-mix); memfrac 0.85 OOM aborted the probe → Studio self-stopped (results/runs/20261008-1845_session3_backends) |
| 2026-10-08 | Lightning GCP | L4 | ~3.2 | ~2.6 (est.) | GPU #3b: probe v2 (5 variants) · winner · capacity baseline + flashinfer-mixed · validation U=214 · FP8 quality OOM ×2 (results/runs/20261008-2029_session3_backends) |
| 2026-10-08 | Lightning GCP | CPU | ~0.2 | ≈ 0 | copy #3b results back (2 short CPU starts) |
| 2026-10-08 | Modal | CPU + L4 | ~0.4 | $0.3 of $30 credit | Modal setup: image (Studio SGLang freeze), models → Volume, check, parity probe (C 1/4) |
| 2026-10-09 | Modal | 2×L4 + L4 | ~0.3 | ~$0.8 of $30 credit | F7 FP8 quality (one engine per GPU): KL 0.027, top-1 95.4 % · FP8 capacity started, stopped after ~3 min (moved to GPU #4) |
| 2026-10-09 | Lightning GCP | L4 | ~1.6 | ~1.3 (est.) | GPU #4 part 1: preflight · quality (bf16 OOM) · probe 4 variants · winner fp8 · capacity 6 levels → Studio stopped by accident at 14:30 (hand-made chain script) |
| 2026-10-09 | Lightning GCP | L4 | ~1.7 | ~1.3 (est.) | GPU #4 resumed (same id): capacity · validate U=498 · cache on/off/HiCache · push; then GPU #4c chained (int4 lean): INT4 ✓ quality + probe; self-stopped 16:28 · balance before: 19.51 |
| 2026-10-09 | Lightning GCP | L4 | ~1.1 | ~0.85 (est.) | GPU #4d validate-u: FP8 at U 300/375/450 → standard 0.85/0.84/0.82 (flat: prefill stalls); ~20 min lost to 2 failed starts (dead laptop watcher, refused git pull → PR #61) |
| 2026-10-09 | Lightning GCP | L4 | ~0.6 | ~0.5 (est.) | GPU #4e validate-chunk: FP8 + chunk 256 at U 300/450 → std 0.86/0.84 (stalls gone, TTFT misses up); self-stopped |
| 2026-10-10 | Lightning GCP | L4 | ~0.5 | ~0.4 (est.) | GPU #4f/#4g validate-chunk512/1024 in one start: FP8 at U 450 → std 0.80 / 0.82 (256 stays best at 0.84); self-stopped 10:30 |
| 2026-10-10 | Lightning GCP | L4 | ~1.6 | ~1.3 (est.) | ONE start, 8 plans: #4h compile 0.75 · #4i lpm 0.79 · #6a FP8+LoRA OK · #6b–f LoRA 0.65/0.64/0.64/0.56/0.56; self-stopped ~13:20 (copy-back: rsync missing, pulled from HF) |
| 2026-10-10 | Lightning GCP | L4 | ~1.0 | ~0.8 (est.) | ONE start (3rd attempt; #1 tmux fail, #2 DNS loss): #4j pdmux crash (SGLang bug) · #6g LoRA triton 0.62 · #7a vLLM 0.61 (vs SGLang 0.84); copy-back failed, pulled from HF |
| 2026-10-11 | Lightning GCP | L4 | ~1.2 | ~1 (est.) | 4 starts: #7b/#7c vLLM + triton linear 0.825 / 0.780 (~0.7 h) · #4k/#4l/#4m+#4n pdmux crashes (SGLang 0.5.20 bug; STOPPED, note 09 part 2); watcher worked, self-stopped each time |
| 2026-10-11 | Lightning GCP | L4 | ~2.4 | ~1.9 (est.) | ONE start, chain + deadman: #8a SGLang chunk 256 / #8b vLLM triton 256 at U 150-900 (note 10); Studio self-stopped ~20:21 local, no laptop |
| 2026-10-11 | Modal | L40S ×3 | ~1.8 | ~$5 (est.) | M1-M3 (#9a/#9b/#9c) at U 450/900/1350: std 0.98-1.00, relaxed 1.0 (note 10); ~$4.2 + ~$0.8 first launch aborted after ~8 min (tight --hours) |
| 2026-10-11 | Modal | L40S ×2 | ~2.0 (1.0 each) | ~$4.6 (est.) | #10a/#10b adaptive max-capacity search, detached, stopped by the user after ~60 min: 5 levels each (U 1434-2700 / 1518-2700); std capacity ~1450 SGLang / ~1650 vLLM (note 14); the earlier aborted 3-run attempt is logged above |
| 2026-10-11 | Lightning GCP | L4 | ~0.1 | ~0.1 (est.) | #11a quality-vllm: only vllm-fp8 measured (244 s + vLLM start), gate PASS (note 15) |
| 2026-10-12 | Lightning GCP | L4 | ~2.25 | ~1.8 (est.) | ONE start: #12a SGLang (4038 s) + #12b vLLM (3988 s) final configuration, 2 levels x 3 seeds each (note 15) |
| 2026-10-12 | Lightning GCP | L4 | ~3.2 | ~2.8 (est.) | ONE start, 6 plans: #13a-d SGLang LoRA capacity (validate 2014 / 1335 / 1360 / 704 s) + #14a vLLM LoRA preflight (244 s) + #14b vLLM LoRA capacity (2659 s); 1 seed, note 08 §7. Hours and credits are estimates (steps.txt validate time sums to 2.3 h plus engine starts) |
| 2026-10-12 | Modal | L4 ×2 | ~0.73 | ~$1.6 (est.) | #15a two-l4-replicas (round robin): validate cut at 1451 s (exit 1, no U=1100; summary crash fixed by #94); U 400/520/800 (note 16 section 8); container ~$2.2/h estimate |
| 2026-10-12 | Modal | L4 ×2 | ~0.8 | ~$1.8 (est.) | #15b two-l4-tp2: validate 2791 s + record 22 s, 4 levels incl. U=1100 collapse (note 16 section 8); ~$2.2/h estimate |
| 2026-10-12 | Modal | L4 ×2 | ~0.8 | ~$1.7 (est.) | #15c two-l4-length: validate 2746 s + record 28 s, 4 levels (note 16 section 8); ~$2.2/h estimate |
| 2026-10-12 | Modal | L4 ×2 | ~0.6 | ~$1.3 (est.) | #16b pd-debug (SGLang PD matrix, 11 variants): matrix 1783 s + record; 9 OK, fake no start, tcp-pool-off fails (note 18 section 7); cost not read from Modal, ~$2.2/h estimate |
| 2026-10-12 | Modal | L4 ×2 | ~1.0 | ~$2.2 (est.) | #16d two-l4-pd (SGLang PD rerun, tcp-fix settings): validate 3289 s + record 57 s, 4 levels, standard 0.569 / 0.243 / 0 / 0 (notes 16 section 8, 18 section 7); ~$2.2/h estimate |
| 2026-10-12 | Modal | L4 ×2 | ~0 | ~$0 (est.) | #17b pd-debug-vllm: both steps skipped by the deadline guard (0 s of work, container start only); duration unknown |
| 2026-10-13 | Modal | L4 ×2 | ~0.3 | ~$0.7 (est.) | #17c pd-debug-vllm: matrix 1052 s + record 29 s; 8 NIXL variants no start (UCX), mooncake-tcp degrades (note 19 section 10); ~$2.2/h estimate |
| 2026-10-13 | Modal | L4 ×2 | ~0.9 | ~$2.0 (est.) | #16e two-l4-pd (SGLang PD, prefill chunk 2048): validate 3080 s + record 26 s, 4 levels, standard 0.736 / 0.617 / 0 / 0 (note 16 section 8); ~$2.2/h estimate |
| 2026-10-13 | Modal | L4 ×2 | unknown | unknown | #15d two-l4-length (threshold 3000, 3 seeds): validate lost (client call cancelled) after U=520 finished (3 seeds); only record 21 s logged; duration unknown, rerun is 15f (note 16 section 8) |
| 2026-10-13 | Modal | L4 ×2 | ~0.4 | ~$0.9 (est.) | #15e two-l4-length (threshold 4000, seed 1): validate 1438 s + record 22 s + report 9 s, U=520 / 800, standard 0.930 / 0.824, worse than 3000 (note 16 section 8); ~$2.2/h estimate |
| 2026-10-13 | Lightning GCP | L4 | ~0.4 | ~0.3 (est.) | #20a best-case-l4: best-case 1274 s (vLLM + SGLang, C 1-128, 60 s per level) + report 5 s; hours from steps.txt plus engine starts, credits from the earlier ~0.8 credit/h; note 21 |
| 2026-10-14 | Modal | L4 ×2 | ~1.1 | ~$2.4 (est.) | #15f two-l4-length (threshold 3000, U=640 / 800, 3 seeds): validate 3947 s + record 18 s + report 11 s; standard 0.931 / 0.894 (note 16 section 8); ~$2.2/h estimate |
| 2026-10-14 | Modal | L4 | ~0.5 | ~$1.5 (est.) | #19b trtllm-l4-screen (TRT-LLM FP8 qwen3-4b-fp8, U=260 / 320, 1 seed): smoke 249 s + validate 1425 s + record 14 s; standard 0.667 / 0.672, gate not met, stop (note 22 section 8) |
| 2026-10-14 | Modal (backup) | L4 ×4 | ~0.3 | ~$1.3 (backup spend) | #18s four-l4-length smoke (layout B, U=800, 1 seed): validate 901 s; standard 0.883, long replica saturated (note 16 section 9.3). A first try queued ~20 min for 4 GPUs without cost |
| 2026-10-14 | Modal (backup) | L4 ×4 | ~0.5 | ~$2.6 (backup spend) | FAILED attempts of #18e four-l4-length-2x2: (1) validate skipped for time, (2) laptop disconnected without --detach, (3) Modal preemption; no usable result, rerun below |
| 2026-10-14 | Modal (backup) | L4 ×4 | ~0.3 | ~$1.1 (backup spend) | #18e four-l4-length-2x2 (2 long + 2 short, U=800, 1 seed): validate 812 s; standard 0.956 (note 16 section 9.5) |
| 2026-10-14 | Modal (backup) | L4 ×4 | ~0.3 | ~$1.25 (backup spend) | #18g four-l4-length-2x2 (U=1200, VALIDATE_WORKERS=4): validate 825 s; standard 0.925 (note 16 section 9.5) |
| 2026-10-14 | Modal (backup) | L4 ×4 | ~0.7 | ~$2.8 (backup spend) | #18h four-l4-length-2x2 capacity search (U=1500 / 1800 / 2400, 4 workers; 1200 reused from 18g): validate 2139 s; standard 0.838 / 0.844 / 0.636, edge 1200-1500 (note 16 section 9.5) |
| 2026-10-14 | Modal (backup) | L4 ×4 | ~0.4 | ~$1.9 (backup spend) | #18i four-l4-length-sticky screen (2+2 + prefix_hash, U=1500): validate 1464 s incl. a U=1 probe; standard 0.834 (note 16 section 9.6) |
| 2026-10-14 | Modal (backup) | L4 ×4 | ~0.4 | ~$2.0 (backup spend) | #18k four-l4-pd screen (2P+2D, U=1500): validate 1570 s incl. a U=1 probe; standard 0.000 (note 16 section 9.6) |
| 2026-10-14 | Modal (backup) | L4 ×4 | ~0.2 | ~$1.1 (backup spend) | #18j four-l4-length-t4k screen (2+2, threshold 4000, U=1500, VALIDATE_REPEATS): validate 837 s; standard 0.845 (note 16 section 9.6) |
| 2026-10-14 | Modal (backup) | L4 ×4 | ~0.3 | ~$1.0 (backup spend) | FAILED #18l four-l4-length-2x2-seeds: preempted after ~11 min, resumed with 28 min left, validate skipped for time; no result (resume path verified) |
| 2026-10-14 | Modal (backup) | L4 ×4 | ~0.4 | ~$1.8 (backup spend) | #18m four-l4-length-2x2-seeds (2+2, U=1200, seeds 2 and 3, --hours 1.5): validate 1476 s; standard 0.918 / 0.929, 3 seeds 0.924 ± 0.006 (note 16 section 9.6) |

| 2026-10-14 | Modal (backup) | L4 ×4 | ~0.3 | ~$1.0 (backup spend) | #18n four-l4-length-admit (2+2, caps 12/16, U=1500, seed 1): validate 14 min; standard 0.751, 14.9% rejected (note 16 section 9.7) |
| 2026-10-14 | Modal (backup) | L4 ×2 | ~0.4 | ~$0.9 (backup spend) | #23a moe-l4-probe (30B-A3B FP8, tp2 vs ep2, C = 1/4/8/16): C=1 TPOT 11.1 / 12.1 ms; tp2 faster (note 23) |
| 2026-10-14 | Modal (backup) | L4 ×2 | ~0.45 | ~$1.0 (backup spend) | #23b moe-l4-capacity (30B-A3B FP8 tp2, start 160): standard 0.669 at U=160, edge < 160 (note 23) |
| 2026-10-14 | Modal (backup) | L4 ×1 | ~0.7 | ~$0.7 (backup spend) | PARTIAL #24a one-l4-edge-seeds: cancelled after 40 min; U=225 3 seeds standard 0.906 ± 0.017, U=240 not run |
| 2026-10-15 | Modal (backup) | L4 ×1 | ~0.7 | ~$0.9 (backup spend) | #25a one-l4-embed-sidecar (LLM + Qwen3-Embedding-0.6B sidecar, 0.2 calls/s, U=225, 3 seeds): LLM standard 0.904 ± 0.020, embedding p95 54-63 ms (note 26) |
| 2026-10-15 | Modal (backup) | L4 ×1 | ~0.35 | ~$0.45 (backup spend) | #25b one-l4-embed-sidecar-stress (20 calls/s, seed 1): LLM standard 0.462, embedding p95 319 ms (note 26) |
| 2026-10-15 | Modal (backup) | L4 ×1 | ~0.1 | ~$0.3 (backup spend) | FAILED #25c one-l4-embed-vlm-sidecar x2: cancelled after 3 min (laptop sleep suspected), then LLM OOM at CUDA-graph capture with mem fraction 0.75; no result (note 26) |
| 2026-10-15 | Modal (backup) | L4 ×1 | ~0.6 | ~$0.9 (backup spend) | #25c one-l4-embed-vlm-sidecar (LLM + embedding + VLM on one GPU, LLM fraction 0.60, 3 seeds, spawned): LLM standard 0.508 ± 0.028, VLM TPOT p95 58-61 ms (note 26) |
| 2026-10-15 | Modal (main) | L4 ×1 | ~0.3 | ~$0.3 (main spend) | #25e one-l4-embed-sidecar-2cps (embedding 2 calls/s, seed 1): LLM standard 0.858, embedding p95 81 ms (note 26) |
| 2026-10-15 | Modal (main) | L4 ×1 | ~0.3 | ~$0.35 (main spend) | #25g one-l4-embed-sidecar-1cps (embedding 1 call/s, seed 1): LLM standard 0.870, embedding p95 73 ms (note 26) |
| 2026-10-16 | Modal (backup) | L4 ×1 | ~0.6 | ~$0.6 (backup spend) | #26a one-l4-qwen3vl-text (Qwen3-VL-4B-FP8 on text requests, U=225, 3 seeds): standard 0.664 ± 0.069 vs 0.906 for the 4B; prefill CUDA graph off for multimodal (note 26) |
| 2026-10-16 | Modal (backup) | L4 ×1 | ~0.1 | ~$0.1 (backup spend) | FAILED #26b one-l4-qwen3vl-text-piecewise: tc_piecewise prefill graph asserts with mixed chunk at start (note 26) |
| 2026-10-16 | Modal (backup) | L4 ×1 | ~0.5 | ~$0.5 (backup spend) | #26c one-l4-qwen3vl-text-vllm (Qwen3-VL text-only, vLLM, U=225, seed 1): standard 0.888 (note 26) |
| 2026-10-16 | Modal (backup) | L4 ×1 | ~1.0 | ~$1.1 (backup spend) | #27a one-l4-vlm-capacity-sglang (images): standard holds 300, fails 400, ok-partial (note 28) |
| 2026-10-16 | Modal (backup) | L4 ×1 | ~1.0 | ~$1.1 (backup spend) | #27b one-l4-vlm-capacity-vllm (images): standard holds 300, fails 400, ok-partial (note 28) |
| 2026-10-16 | Modal (backup) | L4 ×1 | ~0.6 | ~$0.9 (backup spend) | #27c one-l4-vlm-capacity-sglang (300-400, 2 workers): standard 0.958 at 350, 0.756 at 400 (note 28) |
| 2026-10-16 | Modal (backup) | L4 ×1 | ~0.35 | ~$0.4 (backup spend) | #28a one-l4-embed-capacity-sglang: 59.8 calls/s at p95 82 ms, 36.6k tokens/s batch (note 29) |
| 2026-10-16 | Modal (backup) | L4 ×1 | ~0.35 | ~$0.4 (backup spend) | #28b one-l4-embed-capacity-vllm: 68.8 calls/s at p95 60 ms, 33.9k tokens/s batch (note 29) |
| 2026-10-16 | Modal (backup) | L4 ×1 | ~0.6 | ~$0.7 (backup spend) | #27d one-l4-vlm-seeds-sglang (images, U=350, 3 seeds): 0.971 +- 0.038 (note 28) |
| 2026-10-16 | Modal (backup) | L4 ×1 | ~0.6 | ~$0.7 (backup spend) | #27e one-l4-vlm-seeds-vllm (images, U=300, 3 seeds): 1.000 +- 0.000 (note 28) |
| 2026-10-17 | Modal (backup) | CPU 1 core x several apps | ~1.0 | ~$0.25 (backup spend) | #spike S1-S6 (note 35): fake engine, SSE 30 min ok, 303 after 151 s on a cold pool, min_containers immediate |
| 2026-10-17 | Modal (backup) | CPU several apps | ~1.0 | ~$0.4 (backup spend) | #spike part 2 (note 36): in-region S2/S5/S6, scaledown 60 s -> 126 s, 300 s -> 354 s; Flash deployed, not measured |
| 2026-10-17 | Modal (backup) | L4 x1 (+CPU) | ~0.5 | ~$0.75 (backup spend) | #S7 attempts: missing PATH (ninja) restart loop, then partial run (note 38) |
| 2026-10-17 | Modal (main) | L4 x1 (+CPU) | ~0.3 | ~$0.31 (main spend) | #S7 complete pair: TPOT same, TTFT +0.2-0.5 s cross region (note 38) |
| 2026-10-23 | Modal (ngocle) | L4 ×1 (+16 / 128 GiB RAM) | ~2.2 | ~$3.5 (estimate: 1.26 + 2.28 per plan; check Modal billing) | #29a one-l4-hicache-radix / #29b one-l4-hicache-64 (1 seed, U=260 and 520, run 20261023-1225): prefix hit 23.1 -> 34.6 % (U=260), 16.0 -> 29.2 % (U=520); prefill busy -15 %; standard 0.914 -> 0.927 (260), 0.582 -> 0.770 (520); verdict supported (note 20 §5) |
| 2026-10-23 | Modal (ngocle) | L40S x1 | ~2.6 | ~$3.5 (estimate, half of the measured $7.95 for 30c-31c; ngocle balance 17.47 -> 9.52) | #30a / 30c / 30d / 30e TensorRT-LLM on one L40S: budget 256 fails (standard 0.001 at U 1350/1518; 0.82 / 0.89 at 450/900); budget 2048 holds 1518 (0.933), 1687 at 0.891 (Step 167) |
| 2026-10-23 | Modal (ngocle) | A100-80GB x2 (NVLink) | ~1.5 | ~$4.5 (estimate, half of the measured $7.95 for 30c-31c; ngocle balance 17.47 -> 9.52) | #31a / 31b / 31c Dynamo 1.6.0: KV router vs round-robin, standard 0.983 / 0.960 / 0.863 vs 0.898 / 0.871 / 0.652 at U 1500 / 2250 / 3000; NIXL fails, no prefill/decode split (Step 168) |
| 2026-10-24 | Modal (ngocle) | L4 x1 + 96 GiB RAM (32b), L4 x1 (32a) | ~1.4 | ~$2 (estimate; check Modal billing) | #32a / 32b vLLM native KV offload at U=320 (1 seed): prefix hit 23.3 -> 34.8 %, standard 0.904 -> 0.915 (noise), host hits counted, FP8 KV works (Step 169) |
| 2026-10-24 | Modal (ngocle) | L4 x1 + 96 GiB RAM (33b), L4 x1 (33a) | ~1.4 | ~$2 (estimate; check Modal billing) | #33a / 33b vLLM native KV offload at U=520 (1 seed): prefix hit 16.2 -> 28.9 %, standard 0.783 -> 0.799 (noise) (Step 170) |
| 2026-10-30 | Modal (ngocle) | L4 x1 | ~0.7 | ~$0.79 (billing 24.21 -> 25.00) | #34a trtllm-l4-b2048 (TRT-LLM, token budget 2048, U 150/225/300, 1 seed, telemetry on): standard 0.767 / 0.772 / 0.788, fails from U=150; noise label clean (Step 190). First launch failed before any GPU (worktree lacked data/corpus), no cost |
| 2026-10-30 | Modal (ngocle) | L4 x1 | ~1.1 | ~$1.26 (billing 25.00 -> 26.26) | #34b one-l4-soak-200 (SGLang, U=200, one 60 min window, 1 seed): standard 0.923, 2053 requests all ok; TTFT p90 flat over six 10-min windows; VRAM 23.42 -> 23.52 GB (Step 190) |
| 2026-10-30 | Modal (ngocle) | L4 x1 | ~0.7 | ~$0.78 (billing 26.23 -> 27.01) | #34c trtllm-l4-b2048 repeat of 34a (same plan and seed, new container): standard 0.768 / 0.789 / 0.776 at U 150 / 225 / 300, within 0.02 of 34a (Step 191) |

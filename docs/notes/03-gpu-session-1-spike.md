# 03 — GPU session #1: feasibility spike + first real capacity run

*2026-09-27 · Studio `inference-devbox-gcp`, 1×L4, SGLang 0.5.20 · ~51 min L4 (≈ 0.67 credits)*
Reports: `results/explore/20260927-1142_spike_NVIDIA-L4/`, `…-1222_spike…/` · run: `results/g1-dev-qwen3-0.6b/20260927-120038/`

## Spike results

| Case | Result | What it tells us |
|---|---|---|
| base-0.6b | ✅ ready 87 s, TPOT 4.4 ms; **exact length 200/200** | Qwen3 on SGLang works; output lengths hold (`ignore_eos` + `min_tokens`) |
| kv-fp8 | ✅ TPOT 5.4 ms | FP8 KV cache works on L4 (technique 2) |
| weights-fp8-4b | ✅ **TPOT 20.8 ms** (bf16: 32.6) | official FP8 checkpoint works; −36 % TPOT at batch 1 (technique 1) |
| fp8-full-4b | ✅ TPOT 21.0 ms, 16k prompt TTFT 3.8 s | FP8 weights + FP8 KV together — the likely final configuration |
| base-4b | ✅ **TPOT 32.6 ms at batch 1** (paper: 26.8 → ~82 % of peak bandwidth); logprobs top-5 ✅; 16k prompt TTFT 5.3 s | exact length showed 199/200 → client bug, fixed (see below) |
| prefix-report | ✅ repeated 16k prompt: **16 014 cached tokens**; `/metrics` has `sglang:cache_hit_rate` | prefix-cache hit rate is measurable (technique 3) |
| no-radix | ✅ no cached tokens | the on/off baseline for technique 3 |
| chunked-512 | ✅ 16k prompt TTFT 2.0 s (0.6B) | technique 4 knob works |
| flashinfer-4b | ✅ ready **133 s**, then **61 s** on re-run; TTFT 127 ms vs 210 ms (Triton), same TPOT | JIT cache is reused → FlashInfer is viable for report runs |
| ngram-0.6b | ✅ but **first request TTFT 122 s** | works; a very slow first request needs a closer look before technique 6 |
| lora-0.6b, lora-4b-swap | ❌ (our bug) | `--lora-paths` needs one argument per adapter; we passed one joined string → fixed |
| eagle3-4b | ❌ (real finding) | the EAGLE3 draft was trained for Qwen3-4B (40k context); 2507 declares 262k → SGLang refuses unless `SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1` |

**Re-run 20:08 (~13 min L4, ≈ 0.17 credits, fixed code `8f76d34`):**
- base-4b ✅ — exact length **200/200**, logprobs top-5, 16k prompt; TPOT 31.2 ms
- lora-0.6b ✅ — multi-LoRA works with Qwen3
- lora-4b-swap ✅ — **6 rank-64 adapters with `max-loras-per-batch 2`, all 6 answer** (adapters are swapped in/out);
  TPOT 34.1 ms vs 31.2 ms without LoRA → ~9 % overhead at a single request
- eagle3-4b ❌ — again: the context override never reached the engine (`CASE_ENV` declared but not passed — our bug,
  now fixed with a guard test). **Still to run.**
Not covered yet (need 2 GPUs or their own install): PD disaggregation (`mooncake_tcp` exists), TP=2, MoE 30B-A3B, vLLM, TRT-LLM.

## First real capacity run (qwen3-0.6b, synthetic 1000 → 250, Z = 30 s) — and why it is wrong

| | strict | standard | relaxed |
|---|---|---|---|
| measured "users" | 30 | 56 | 68 |
| `make predict` (0.6B) | 290 | 355 | 397 |

At every level **n = U**: each user sent exactly one request in the window. All users started at the same instant and
the window (40 s) was barely longer than one think time (30 s) — so we measured **a burst of U simultaneous requests
(≈ C)**, not U users in a steady state. Compared with the predicted C = 104 for 0.6B, 56 simultaneous requests is plausible.

Fixes (`bench/domain/users.py`, tested):
- users' first requests are **spread uniformly over [0, Z]** (default: the spec's mean think time);
- warm-up **≥ Z + R** so the population is desynchronized before measuring;
- the window is **extended until `min_requests`** (200–300) were sent, capped by `max_measure_s`;
- throughput is divided by the **actual** window length.

## Mistakes to not repeat
1. **`engine.py` did not put the venv `bin/` on PATH** → SGLang could not find `ninja` (same as failure 7 in note 01).
   The lesson lived in `smoke_test.sh` but not in the new code. Fixed + tested.
2. **`git pull` inside tmux has no SSH agent** → the pull failed silently and the re-run used old code (~12 min wasted).
   Rule: `ssh -A … 'git pull'` *before* creating the tmux session, and print `git log -1` in the run log.
3. A streamed token can decode to `""` (incomplete UTF-8) → count every chunk with a `content` key as a token.
4. A scripted edit that silently did not match (formatter had re-wrapped the code) left the EAGLE3 env unused →
   check edits landed; guard tests now cover the spike's case table.
5. `make test | tail -1` returns tail's exit code, so a red test got committed once → `set -o pipefail`.

# 09 — GPU session #4j / #6g / #7a: pdmux, LoRA triton backend, vLLM (one L4)

*2026-10-10 12:47–13:19 (Studio UTC), plans 4j, 6g, 7a of ONE Lightning start (third attempt) · runs
`results/runs/20261010-1632_session{4j,6g,7a}_*` · method as #4d–#4i: U = 450, real think time, 10 min.*

## 1. Results @ U = 450, 10 min, 0 failed requests

std = standard SLO attainment (TTFT 1.0 s, rag/code 2.0 s; TPOT 50 ms).

```
run                              n    std    TTFT miss  TPOT miss  TTFT p50  TTFT p90  TPOT p50  TPOT p90  longest-gap p90
4d SGLang default               711   0.817    6.5%      12.9%      0.30 s    1.12 s    27 ms     55 ms     617 ms
4e SGLang chunk 256 (ref)       710   0.842   13.0%       4.6%      0.43 s    1.64 s    27 ms     43 ms     104 ms
4i SGLang lpm (same day)        740   0.785   17.4%       7.8%      0.51 s    2.10 s    29 ms     48 ms     103 ms
7a vLLM 0.30.0 budget 256       737   0.607   32.0%      18.5%      0.77 s    3.59 s    31 ms     57 ms     111 ms
6c LoRA r16x16 zipf csgmv       741   0.637   30.8%      17.5%      0.78 s    3.63 s    32 ms     56 ms     105 ms
6g LoRA r16x16 zipf triton      741   0.621   32.5%      18.5%      0.80 s    3.41 s    33 ms     56 ms     113 ms
```

7a prefix hit 0.13 (from `cached_tokens`).

## 2. #4j pdmux: engine crashed at start (not an L4 limit)

`validate` failed after 119 s. SGLang 0.5.20 bug, `server.log`:

```
  File ".../sglang/srt/managers/scheduler.py", line 560, in __init__
    self.init_pdmux()
  File ".../sglang/srt/multiplex/multiplexing_mixin.py", line 40, in init_pdmux
    initialize_stream_groups(self.gpu_id, self.pdmux_config)
AttributeError: 'Scheduler' object has no attribute 'gpu_id'
```

0.5.20 moved it to `self.ps.gpu_id` (`scheduler.py:1009`); the pdmux path is untested upstream. Fix later (user):
one-line patch in the staged venv, or a newer SGLang. Then re-run #4j.

## 3. #7a vLLM 0.30.0: 0.61 vs SGLang 0.84

- `server.log`: "Your GPU does not have native support for FP8 computation but FP8 quantization is being used.
  Weight-only FP8 compression will be used leveraging the Marlin kernel". On L4 (sm89) vLLM runs FP8 weights
  weight-only (bf16 compute + dequant); SGLang runs real FP8 → slower prefill → longer queue → TTFT misses.
- `max-num-batched-tokens 256` counts decode tokens too → less prefill room per step than SGLang chunk 256.
- FlashInfer attention auto-picked; FP8 KV scale 1.0 (no checkpoint scales).
- Startup ~7 min (torch.compile 70 s, piecewise CUDA graph capture, first size 82 s); KV cache 13.17 GiB;
  KV usage < 6 %, running <= ~8, waiting 0 in the logged samples.
- Verdict: SGLang stays the engine on L4. vLLM only worth retrying with a real-FP8 path (not on sm89) or bf16
  weights (not planned).

## 4. #6g LoRA triton backend

triton ≈ csgmv (0.62 vs 0.64, within run-to-run spread). It does not win back the LoRA cost (extra prefill work).

## 5. Caveat

All 2026-10-10 SGLang runs are ~5 pt below #4e (4i 0.79, 4h 0.75). Decision: NOT to re-measure a noise control.

## 6. Cost: 3 attempts

- #1 failed at tmux launch (`could not start the chain in tmux:` with empty stdout; the watcher captures only
  stdout → capture stderr too). Studio up ~15 min incl. a 10 min scp copy-back timeout.
- #2 never started: laptop lost DNS to lightning.ai; watcher stop retries failed but the Studio was already Stopped.
- #3 ran OK.
- ~1 h L4 total ≈ 0.8 credit. Watcher copy-back still fails (no rsync/scp timeout); results pulled from HF with
  `make runs-pull SESSION=runs/<dir>`.

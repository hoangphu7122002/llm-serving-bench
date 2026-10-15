# 27 — Model selection: why Qwen3-4B-Instruct-2507 and Qwen3-Embedding-0.6B (method + an honest re-check, 2026-10-15)

Why: a reader of the report should see that the two models were chosen by a rule, not by habit. We set the problem
ourselves, so the rule starts from the workload, not from a given model. This note writes the rule down, applies it
today, and says where it does and does NOT land on the two models we measured.

Legend: every benchmark, license, date, context length, download count and feature comes from a page listed in
**Sources** (read 2026-10-15). **nf** = not found on the source. **PREDICTED** = paper model, no GPU. **MEASURED** =
our runs. Nothing here was run on a GPU.

## 0. Result first

| question | answer |
|---|---|
| Does the rule, applied today with a 12-month window, pick Qwen3-4B-Instruct-2507? | **No.** It is 14 months old (2025-08-05), outside the window. Inside the window no candidate both passes the hard filters and has a full serving-mode (non-thinking) score; the one that would (Granite 4.1-8B) has a closed language list without Vietnamese. |
| With an 18-month window (the fallback, §5)? | **Yes.** Qwen3-4B-2507 is the best serving-mode score that fits one L4 (71.7), and the only one above the 90% floor. It is also on the Pareto front (quality vs predicted users per $). |
| If thinking-mode scores are accepted as the quality signal? | The rule picks **Qwen3.5-4B** (score 70.4, predicted 76 users). But its scores are with thinking on, and thinking breaks our short-answer SLO (§6). Qwen3.5-4B is the first challenger to measure. |
| Does the rule pick Qwen3-Embedding-0.6B? | **No.** It picks **microsoft/harrier-oss-v1-0.6b**: same size and architecture (Qwen3, 0.6B, so the same cost), MMTEB 69.0 vs 64.3. Qwen3-Embedding-0.6B is at 92.6% of the best and fails a 95% floor. |

So the study models are defensible (the LLM by the fallback window; the embedding as a same-cost model), but the
rule does not uniquely select them today. §6 lists what would close the gap (~$1 per candidate on one L4).

## 1. Requirements (written from the workload, before looking at models)

| # | requirement | from |
|---|---|---|
| R1 | Tasks: chat, RAG answers, code. Session mix chat 46.7% / rag 30.5% / code 22.8% (requests 76.6 / 13.4 / 10%) | `workloads/specs/assistant-mix.yaml`, note 13 |
| R2 | Long prompts: rag first prompt median 3354 / p90 5996 tokens, code p90 6251, chat grows over up to 20 turns; ~29% of prompts >= 3000 tokens → **context >= 16k** | spec, `docs/reports/final-capacity-summary.md` |
| R3 | Short answers: median output 46 (chat) / 15 (rag) / 8 (code) tokens; TPOT <= 50 ms at the standard tier → **a non-thinking mode must exist** and the quality signal must be in that mode | spec, `config/slo.yaml` |
| R4 | Hardware: **one L4, 24 GB**, FP8 weights + FP8 KV, room for KV of several 16k requests | `config/hardware.yaml`, notes 07/15 |
| R5 | Engine: **SGLang 0.5.20** native model class (the engine of every report run) | `scripts/vendors/modal/sglang-requirements.txt` |
| R6 | License: commercial use with no user or revenue cap → Apache-2.0 or MIT | owner rule |
| R7 | Must work: tool / function calling, JSON output, multilingual incl. **Vietnamese**, a chat template | owner rule |
| R8 | Embedding: RAG retrieval, inputs <= 512 tokens, shares the LLM's L4 (note 26) | notes 25, 26 |

JSON output: SGLang 0.5.20 ships xgrammar 0.2.1 + llguidance (requirements file), so constrained JSON is an engine
feature for every model; the card is only checked for a tool-calling claim.

## 2. Candidate pool (fixed rule, not hand-picked)

Rule: open weights on Hugging Face; first upload (`createdAt`, HF API) on or after **2025-10-15** (12 months before
the day the rule runs); license R6; fits R4; native in SGLang 0.5.20 (R5: the architecture string of `config.json`
is an `EntryClass` in `sglang/srt/models/` of the 0.5.20 wheel); context >= 16k (`max_position_embeddings`). Families
searched with the HF API (newest 400 repos per author): Qwen, google, meta-llama, mistralai, microsoft, ibm-granite,
allenai, HuggingFaceTB, LiquidAI, nvidia, openai. Per size class and family: the newest instruct model; base,
quantized, guard and domain models skipped; a VL model is skipped when the same generation has a text chat sibling
(Qwen3-VL → Qwen3-2507), kept when the family's main chat model is multimodal (Qwen3.5, Gemma 4, Ministral 3).

- **meta-llama**: newest repo 2025-04-28 (Llama Guard 4 / Prompt Guard 2); no small Llama in the window. **microsoft**:
  no Phi chat model in the window (Phi-4-mini-instruct is 2025-02-19). Both families have no row.

### LLM hard filters

| model | class | released | license | SGLang 0.5.20 | context | FP8 weights | result |
|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B | ~0.6B | 2026-02-28 | Apache-2.0 | `Qwen3_5ForConditionalGeneration` yes | 262,144 | 0.9 GB | pass |
| Qwen3.5-2B | ~2B | 2026-02-28 | Apache-2.0 | yes | 262,144 | 2.3 GB | pass |
| gemma-4-E2B-it | 2.3B eff. | 2026-03-02 | Apache-2.0 | `Gemma4ForConditionalGeneration` yes | 131,072 | 5.1 GB | pass |
| Ministral-3-3B-Instruct-2512 | 3-4B | 2025-10-31 | Apache-2.0 | `Mistral3ForConditionalGeneration` yes | 262,144 | 3.8 GB | pass |
| granite-4.1-3b | 3-4B | 2026-04-06 | Apache-2.0 | `GraniteForCausalLM` yes | 131,072 | 3.4 GB | pass |
| granite-4.2-3b | 3-4B | 2026-08-07 | Apache-2.0 | yes | 131,072 | 3.7 GB | pass |
| Qwen3.5-4B | 3-4B | 2026-02-27 | Apache-2.0 | yes | 262,144 | 4.7 GB | pass |
| gemma-4-E4B-it | 4.5B eff. | 2026-03-02 | Apache-2.0 | yes | 131,072 | 8.0 GB | pass |
| NVIDIA-Nemotron-3-Nano-4B | 3-4B | 2026-03-07 | NVIDIA Open Model License | yes | 262,144 | 4.0 GB | **fail: license** (custom) |
| LFM2.5-2.6B | ~2.6B | 2026-07-28 | LFM Open License v1.0 | `Lfm2ForCausalLM` yes | 131,072 | 2.7 GB | **fail: license** (no commercial use above $10M revenue) |
| Qwen3.5-9B | 7-9B | 2026-02-27 | Apache-2.0 | yes | 262,144 | 9.7 GB | pass |
| Ministral-3-8B-Instruct-2512 | 7-9B | 2025-10-31 | Apache-2.0 | yes | 262,144 | 8.9 GB | pass |
| granite-4.1-8b / 4.2-8b | 7-9B | 2026-04-06 / 08-07 | Apache-2.0 | yes | 131,072 | 8.8 GB | pass |
| Olmo-3-7B-Instruct | 7-9B | 2025-11-19 | Apache-2.0 | `Olmo3ForCausalLM` **no** (Transformers fallback only) | 65,536 | 7.3 GB | **fail: engine** |
| gemma-4-12B-it | 12-14B | 2026-05-23 | Apache-2.0 | `Gemma4UnifiedForConditionalGeneration` yes | 262,144 | 12.0 GB | pass |
| Ministral-3-14B-Instruct-2512 | 12-14B | 2025-10-31 | Apache-2.0 | yes | 262,144 | 13.9 GB | pass |
| Qwen3.6-35B-A3B | MoE | 2026-04-15 | Apache-2.0 | yes | 262,144 | 36.0 GB | **fail: fit** (> 21.6 GB = 90% of 24) |
| gemma-4-26B-A4B-it | MoE | 2026-03-11 | Apache-2.0 | yes | 262,144 | 25.8 GB | **fail: fit** |
| Nemotron-3-Nano-30B-A3B | MoE | 2025-12-04 | NVIDIA Open Model License | yes | 262,144 | 31.6 GB | **fail: license, fit** |
| LFM2.5-8B-A1B | MoE | 2026-05-28 | LFM Open License v1.0 | yes | 128,000 | 8.5 GB | **fail: license** |
| *out of the 12-month window (used in §5 fallback)* | | | | | | | |
| **Qwen3-4B-Instruct-2507** (study) | 3-4B | 2025-08-05 | Apache-2.0 | `Qwen3ForCausalLM` yes | 262,144 | 4.0 GB | out of window |
| **Qwen3-30B-A3B-Instruct-2507** (measured) | MoE | 2025-07-28 | Apache-2.0 | yes | 262,144 | 30.5 GB | out of window; **fail: fit** (measured on 2 x L4) |
| SmolLM3-3B | 3-4B | 2025-07-08 | Apache-2.0 | `SmolLM3ForCausalLM` **no** | 65,536 | 3.1 GB | fail: engine |
| gpt-oss-20b | MoE | 2025-08-04 | Apache-2.0 | yes | 131,072 | nf | reasoning levels low/medium/high only (no non-thinking mode, R3); no benchmark table on the card |
| granite-4.0-micro / h-micro / h-tiny | 3B / 3B / 7B MoE | 2025-09-16 | Apache-2.0 | `GraniteMoeHybridForCausalLM` yes | — | 3.4 / 3.2 / 6.9 GB | closed language list of 12 without Vietnamese (§3b rule) |
| Qwen3-4B-Thinking-2507, Qwen3-VL-4B-Instruct | 3-4B | 2025-08-05, 2025-10-11 | Apache-2.0 | yes | — | — | thinking sibling / VL sibling of the Instruct model (pool rule); not scored |

FP8 weights = parameters from the safetensors metadata x 1 byte (includes vision / audio encoders: conservative).

## 3. Scores

### (a) Answer quality: public numbers only, own model card, mode recorded

Serving-mode score **S** = mean of IFEval, MMLU-Pro, GPQA reported for the **non-thinking / instruct** mode (R3). All
three are needed; code (LiveCodeBench or HumanEval) is shown but not averaged, because no code benchmark is reported
in non-thinking mode by more than one family.

| model | IFEval | MMLU-Pro | GPQA | code | **S** | note |
|---|---|---|---|---|---|---|
| Qwen3-30B-A3B-Instruct-2507 | 84.7 | 78.4 | 70.4 | LCB v6 43.2 | **77.8** | fails fit |
| **Qwen3-4B-Instruct-2507** | 83.4 | 69.6 | 62.0 | LCB v6 35.1 | **71.7** | |
| granite-4.1-8b | 87.06 | 55.99 | 41.96 | HumanEval 85.37 | **61.7** | ¹ |
| granite-4.1-3b | 82.30 | 49.83 | 31.70 | HumanEval 81.71 | **54.6** | ¹ |
| Qwen3.5-2B (non-thinking) | 61.2 | 55.3 | nf | nf | — | 2 of 3 |
| Qwen3.5-0.8B (non-thinking) | 52.1 | 29.7 | nf | nf | — | 2 of 3 |
| Olmo-3-7B-Instruct | 85.6 | nf | 40.4 | LCB v3 29.5 | — | fails engine anyway |
| Nemotron-3-Nano-4B (reasoning off) | 82.8 (prompt) | nf | nf | nf | — | fails license anyway |
| Qwen3.5-4B / 9B, Gemma 4, Granite 4.2 | nf in non-thinking mode | | | | — | thinking-mode numbers only, table below |
| Ministral-3 3B / 8B / 14B Instruct | nf | nf | nf | nf | — | Instruct card table: Arena Hard 0.305 / 0.509 / 0.551, WildBench 56.8 / 66.8 / 68.5 only |

¹ IBM harness: MMLU-Pro 5-shot CoT, GPQA 0-shot CoT; Qwen's harness is not stated the same way. Same metric names,
not the same setup.

Thinking-mode score **T** = mean of MMLU-Pro, GPQA (Diamond), LiveCodeBench v6 as each card reports them (IFEval is
missing for most). Used only in the sensitivity of §6.

| model | MMLU-Pro | GPQA Diamond | LCB v6 | **T** | mode on the card |
|---|---|---|---|---|---|
| Qwen3.5-9B | 82.5 | 81.7 | 65.6 | **76.6** | thinking (default for 4B / 9B) |
| gemma-4-12B-it | 77.2 | 78.8 | 72.0 | **76.0** | not stated ² |
| granite-4.2-8b | 74.04 | 64.14 ³ | 73.24 | **70.5** | thinking (model type "Reasoning") |
| Qwen3.5-4B | 79.1 | 76.2 | 55.8 | **70.4** | thinking |
| granite-4.2-3b | 67.84 | 54.80 ³ | 69.71 | **64.1** | thinking |
| gemma-4-E4B-it | 69.4 | 58.6 | 52.0 | **60.0** | not stated ² |
| gemma-4-E2B-it | 60.0 | 43.4 | 44.0 | **49.1** | not stated ² |
| Qwen3.5-2B (thinking) | 66.5 | 51.6 | nf | — | thinking |
| Ministral-3 Reasoning 3B / 8B / 14B | nf | 0.534 / 0.668 / 0.712 | 0.548 / 0.616 / 0.646 ⁴ | — | Reasoning variants, not the Instruct ones |

² Gemma 4 cards: "results ... are for instruction-tuned models"; thinking on/off not stated; the scores (AIME 2026 77.5%
for 12B) suggest thinking. ³ "GPQA", Diamond not stated. ⁴ LiveCodeBench version not stated. Cross-check: the
LFM2.5-2.6B card re-ran LCB v6 under one harness and got Qwen3.5-4B 60.85 (Qwen's card: 55.8), gemma-4-E4B 63.77
(Google: 52.0): the same benchmark moves 5-12 points between harnesses.

### (b) Must-work features (from the card)

| model | tool calling | languages (Vietnamese?) | non-thinking mode | context |
|---|---|---|---|---|
| Qwen3-4B-Instruct-2507 | yes (BFCL-v3 61.9) | Qwen3: 119 languages, list includes Vietnamese (Qwen3 blog) | instruct-only model | 262,144 |
| Qwen3.5-2B / 4B / 9B | yes (BFCL-V4 43.6 / 50.3 / 66.1, thinking) | 201 languages, list nf | yes (`enable_thinking: False`); 2B default off, 4B/9B default on | 262,144 |
| Gemma 4 E2B / E4B / 12B | yes ("native function calling") | 35+ out of the box, 140+ pre-trained; Vietnamese not named | yes (thinking only with `<\|think\|>`) | 128K / 128K / 256K |
| Ministral 3 | yes (+ "JSON outputting") | list without Vietnamese ("including ...", open) | Instruct variants | 256k |
| Granite 4.1 | yes (BFCL v3 60.8 / 68.27) | **closed list of 12, no Vietnamese** | instruct | 131,072 |
| Granite 4.2 | yes (BFCL v4 52.41 / 52.39) | "tested" list of 12, others "may work" | yes (3 modes) | 128K native |

Rule: a feature the card **excludes** (closed language list without Vietnamese, English only) drops the model; "not
named" is kept and flagged. Granite 4.1 is dropped here; Nemotron-3-Nano-4B ("English") would be too.

### (c) Adoption (a PROXY, not quality)

HF API `downloads` field (period not stated in the HF docs; every `config.json` request counts, ours included) and
likes, read 2026-10-15. Native SGLang = checked in the 0.5.20 wheel.

| model | downloads | likes | card shows SGLang / vLLM commands |
|---|---|---|---|
| Qwen3.5-9B / 4B / 2B | 8,489,640 / 7,946,136 / 3,243,646 | 2,168 / 1,071 / 444 | yes / yes |
| gemma-4-E4B / E2B / 12B | 4,208,952 / 3,215,531 / 1,642,594 | 1,716 / 1,040 / 1,662 | no / no |
| **Qwen3-4B-Instruct-2507** | 3,293,032 (all time 64,252,834) | 1,013 | yes / yes |
| granite-4.1-3b / 8b | 619,077 / 114,184 | 114 / 257 | no / no |
| Ministral-3 3B / 8B / 14B | 108,815 / 115,389 / 115,200 | 307 / 225 / 344 | no / yes |
| granite-4.2-3b / 8b | 44,137 / 113,920 | 111 / 100 | yes / yes |

Documented production use: nf for every candidate (no card names a deployment).

### (d) Resource fit and cost: PREDICTED with the repo's paper model

`uv run python scripts/analysis/model_selection_predict.py` (CPU, ~10 min) →
`results/analysis/model-selection/predict.txt`. Inputs: `config.json` from the Hub + safetensors parameter count;
src/predict domain (`capacity.decode_step_s / prefill_s`, `engine_sim.simulate`), calibrated as in note 12 (prefill at
16.9% of peak, +7.8 ms per decode step, chunk 256), assistant-mix requests rescaled to the means sent in run 8a
(prompt 2004, answer 96), think 351.5 s, 90% of 24 GB. KV per request is counted per layer type (full attention grows
with the context; sliding window holds <= window; Qwen3.5 linear layers hold a fixed fp32 state; Gemma KV-shared
layers hold nothing). Gemma E-models compute with the card's "effective" parameters (2.3B / 4.5B).

| model | KV KiB/token @16k | one 16k request | max 16k requests | tok/s batch 1 (datasheet / calibrated) | 4k prefill | users strict / **standard** / relaxed | std users per $/h ⁵ |
|---|---|---|---|---|---|---|---|
| **Qwen3-4B-Instruct-2507** | 72.0 | 1152 MiB | 14 | 72 / 46 | 0.81 s | <25 / **118** / 459 | 107 |
| Qwen3.5-2B | 7.1 | 114 MiB | 161 | 130 / 65 | 0.46 s | 195 / **819** / 1144 | 745 |
| Qwen3.5-4B | 19.0 | 304 MiB | 53 | 63 / 42 | 0.93 s | <25 / **76** / 386 | 69 |
| Qwen3.5-9B | 19.0 | 304 MiB | 37 | 31 / 25 | 1.93 s | <25 / **<25** / <25 | <23 |
| gemma-4-E2B-it | 3.2 | 51 MiB | 308 | 130 / 65 | 0.46 s | 190 / **831** / 1169 | 755 |
| gemma-4-E4B-it | 8.6 | 138 MiB | 94 | 66 / 44 | 0.90 s | <25 / **81** / 416 | 74 |
| gemma-4-12B-it | 14.0 | 224 MiB | 41 | 25 / 21 | 2.40 s | <25 / **<25** / <25 | <23 |
| Ministral-3-3B | 52.0 | 832 MiB | 20 | 76 / 48 | 0.77 s | <25 / **199** / 497 | 181 |
| Ministral-3-8B | 68.0 | 1088 MiB | 11 | 33 / 26 | 1.79 s | <25 / **<25** / <25 | <23 |
| Ministral-3-14B | 80.0 | 1280 MiB | 5 | 21 / 18 | 2.79 s | <25 / **<25** / <25 | <23 |
| granite-4.1-3b | 40.0 | 640 MiB | 27 | 86 / 52 | 0.68 s | <25 / **314** / 628 | 285 |
| granite-4.2-3b | 40.0 | 640 MiB | 26 | 80 / 49 | 0.73 s | <25 / **270** / 559 | 245 |
| granite-4.1-8b / 4.2-8b | 80.0 | 1280 MiB | 9 | 33 / 27 | 1.76 s | <25 / **<25** / <25 | <23 |

⁵ users / $1.1 per GPU-hour (L4 estimate, `final-capacity-summary.md`). The users column is driven almost only by
prefill cost (~ parameters): a 4k prompt that needs > 1 s alone blocks the queue (note 12). Hybrid attention makes KV
small but does not make prefill cheaper in this model.

## 4. How far the prediction can be trusted (PREDICTED vs MEASURED)

| model, layout | calibrated simulator | calibrated Little (`make predict`) | MEASURED (standard tier) |
|---|---|---|---|
| Qwen3-4B-2507 FP8, 1 x L4 | 118 (this pool); 158 (note 12, run-8a requests) | 3,918 | edge ~225: 3 seeds 0.906 ± 0.017 at U=225 (24a), 0.886 ± 0.021 at U=260 (12a) |
| Qwen3-30B-A3B FP8, 2 x L4 TP2 | not simulated (MoE prefill efficiency unknown) | 1,370 | **fails already at U=160** (0.669, 1 seed, note 23) |

- Simulator: ~1.9x too pessimistic for the dense 4B (118 vs ~225). Little's law: 17x (4B) and >= 8.6x (MoE) too optimistic.
- Use the predicted table for **ordering and fit**, not for user counts. Only the dense Qwen3 architecture on SGLang is
  anchored. Hybrid attention (Qwen3.5 linear, Gemma sliding / KV-shared) and MoE are not validated by any of our runs.
- Measured, not predicted: Qwen3-4B on 1 / 2 / 4 x L4 (notes 15-18), 30B-A3B on 2 x L4 (note 23), engines SGLang vs
  vLLM (same within noise, note 15) and TRT-LLM (standard 0.67, note 22). Everything else in this note is predicted
  or read from cards.

## 5. Decision rule and result

1. Drop every candidate that fails a hard filter (§2) or excludes a must-work feature (§3b).
2. Quality floor, set before looking at cost: **S >= 90% of the best S among the survivors.** No S → cannot pass.
3. Among those above the floor: **highest predicted standard users per $/h**; tie → higher S.
4. Fallback (added while writing this note, after step 1-3 returned nothing; flagged as post hoc): widen the window by
   6 months (cut-off 2025-04-15) and repeat.

**12-month window.** Survivors with an S: Granite 4.1-3B (54.6) and 4.1-8B (61.7) only, and both are dropped by the
Vietnamese rule (closed list). No pick. (Without the language rule: floor 0.9 x 61.7 = 55.5 → 3B fails at 88.6%, 8B
picked with < 25 predicted users.)

**18-month window (fallback).** Adds Qwen3-4B-2507 (S 71.7) and Qwen3-30B-A3B-2507 (S 77.8, fails fit on one L4).
Floor = 0.9 x 71.7 = **64.5**. Granite 4.1-8B 61.7 = 86.0% (and dropped by the language rule anyway), Granite 4.1-3B
54.6 = 76.2%. **Pick: Qwen3-4B-Instruct-2507** (118 predicted / ~225 measured users).

Pareto (serving mode, quality S vs predicted standard users per $/h):

| model | S | users per $/h (PREDICTED) | on the front? |
|---|---|---|---|
| Qwen3-4B-Instruct-2507 | 71.7 | 107 (measured: ~205) | yes (best S that fits) |
| granite-4.1-3b | 54.6 | 285 | yes (cheaper, below the floor) |
| granite-4.1-8b | 61.7 | < 23 | no (dominated by the 4B) |

### Why not (one row each)

| model | why not | number, source |
|---|---|---|
| Qwen3.5-0.8B / 2B | no full serving-mode score; partial one far below | non-thinking MMLU-Pro 29.7 / 55.3, IFEval 52.1 / 61.2 vs 69.6 / 83.4 (Qwen3.5-2B card) |
| Qwen3.5-4B / 9B | no non-thinking scores on the card | thinking T 70.4 / 76.6; predicted 76 / <25 users |
| gemma-4-E2B / E4B / 12B | no IFEval, mode not stated | T 49.1 / 60.0 / 76.0; 12B predicted <25 users |
| Ministral-3 3B / 8B / 14B Instruct | no IFEval / MMLU-Pro / GPQA for the Instruct variants | Instruct table has Arena Hard / WildBench only |
| granite-4.1-3b / 8b | Vietnamese excluded; S below floor | S 54.6 / 61.7 vs floor 64.5 |
| granite-4.2-3b / 8b | thinking-only scores | T 64.1 / 70.5 |
| Olmo-3-7B, SmolLM3-3B | no native SGLang 0.5.20 class | config `Olmo3ForCausalLM` / `SmolLM3ForCausalLM` |
| Nemotron-3-Nano-4B / 30B-A3B, LFM2.5 | license | NVIDIA Open Model License; LFM $10M revenue threshold |
| Qwen3.6-35B-A3B, gemma-4-26B-A4B, Qwen3-30B-A3B | no fit on one L4 at FP8 | 36.0 / 25.8 / 30.5 GB > 21.6 GB; 30B-A3B measured < 160 users on 2 x L4 |
| gpt-oss-20b | no non-thinking mode | card: reasoning levels low / medium / high |

## 6. Sensitivity and threats to validity

| change | serving-mode pick (18-month) | thinking-mode pick (12-month, T, same steps) |
|---|---|---|
| floor 80% | Qwen3-4B (floor 57.3; Granite 8B passes S but language rule) | **granite-4.2-3b** (floor 61.3; 270 users vs Qwen3.5-4B 76) |
| **floor 90%** | **Qwen3-4B** | **Qwen3.5-4B** (floor 68.9: Qwen3.5-9B, gemma-12B, granite-4.2-8B, Qwen3.5-4B pass; only Qwen3.5-4B predicts > 25 users) |
| floor 95% | Qwen3-4B | Qwen3.5-9B (floor 72.8; with gemma-12B, both < 25 users: tie → higher T) |
| strict tier | Qwen3-4B (every passing model < 25 users; tie → S) | tie at < 25 → Qwen3.5-9B at 90% |
| relaxed tier | Qwen3-4B (459) | Qwen3.5-4B (386; granite-4.2-8b < 25) |
| context 8k instead of 16k | no change (every model has >= 65k; only "max requests" doubles for full-attention models) | no change |
| no Vietnamese rule | Qwen3-4B (Granite 8B below 64.5) | no change (no model is dropped by it) |

Threats:
- **Thinking vs serving.** The thinking track mixes quality measured with long reasoning and capacity measured with
  96-token answers: no model delivers both at once. Its pick is a candidate to measure, not a decision.
- **Public benchmarks are not our workload.** Contamination, vendor-run harnesses (5-12 point swings for the same
  benchmark, §3a), no Vietnamese and no RAG-faithfulness score in the mix.
- **Predicted, not measured.** §4: user counts are off by ~2x (dense) and unknown for hybrid / MoE.
- **Adoption is a proxy.** Downloads count every `config.json` request (CI, mirrors, our own fetches).
- **Post hoc pieces.** The fallback window and the Vietnamese rule's "explicit exclusion" reading were fixed while
  writing; both are flagged above.

Not done (and its cost):
- Our own graded answer set (Vietnamese, RAG, code) for the shortlist: not built.
- GPU capacity search for the shortlist: ~$1 per candidate (one 1 x L4 coarse search, ~40-60 min at ~$1.1/h; 24a cost
  ~$0.7 for three seeds at one U). First in line: Qwen3.5-4B (non-thinking), gemma-4-E4B-it, granite-4.2-3b
  (non-thinking).

## 7. Embedding: same funnel

Score **E** = MMTEB (MTEB multilingual) Mean(Task) from the card; retrieval sub-score shown where the card has it.
Floor: **E >= 95% of the best survivor**; cost = memory next to the LLM (bf16 weights) and latency per call at <= 512
tokens. Latency and co-location memory are **pending**: plans `one-l4-embed-sidecar` / `-stress` (sessions 25a / 25b,
note 26), not run.

| model | released | license | SGLang 0.5.20 | params (bf16) | dims / MRL | max tokens | Vietnamese | **E** | retrieval | result |
|---|---|---|---|---|---|---|---|---|---|---|
| harrier-oss-v1-0.6b | 2026-03-30 | MIT | `Qwen3Model` yes | 0.60B (1.2 GB) | 1024 / nf | 32,768 | named | **69.0** ⁶ | nf | pass |
| Qwen3-VL-Embedding-2B | 2026-01-07 | Apache-2.0 | `Qwen3VLForConditionalGeneration` yes | 2.13B (4.3 GB) | 2048 / yes | 32K | 30+ languages, not named | **63.87** | 67.12 | pass |
| embeddinggemma-2 | 2026-09-14 | Apache-2.0 | `EmbeddingGemma2Model` **no** | 0.74B | 768 / 128-512 | 8,192 | nf | 61.36 | nf | fail: engine |
| granite-embedding-311m-multilingual-r2 | 2026-04-20 | Apache-2.0 | `ModernBertModel` **no** | 0.31B | 768 / nf | 32,768 | nf | nf ⁷ | nf | fail: engine |
| jina-embeddings-v5-text-small | 2026-01-22 | CC-BY-NC-4.0 | — | 0.60B | — | — | — | — | — | fail: license |
| Nemotron-3-Embed-1B, LFM2.5-Embedding-350M | 2026-07-14, 2026-05-05 | NVIDIA / LFM license | — | — | — | — | — | — | — | fail: license |
| *out of the 12-month window* | | | | | | | | | | |
| **Qwen3-Embedding-0.6B** (study) | 2025-06-03 | Apache-2.0 | `Qwen3ForCausalLM` + `--is-embedding` yes (our runs) | 0.60B (1.2 GB) | 1024 / yes | 32K | 100+ languages, not named | **64.33** | 64.64 | out of window |
| Qwen3-Embedding-4B | 2025-06-03 | Apache-2.0 | yes | 4.02B (8.0 GB) | 2560 / yes | 32K | as above | **69.45** | 69.60 | out of window |
| bge-m3 | 2024-01-27 | MIT | `XLMRobertaModel` yes | nf (no safetensors metadata) | 1024 / nf | 8,192 | 100+ languages | 59.56 ⁸ | 54.60 ⁸ | out (18 months too) |
| multilingual-e5-large-instruct | 2024-02-08 | MIT | `XLMRobertaModel` yes | 0.56B | 1024 / nf | 512 | 100 languages (XLM-R) | 63.22 ⁸ | 57.12 ⁸ | out (18 months too) |
| gte-multilingual-base | 2024-07-20 | Apache-2.0 | `NewModel` **no** | 0.31B | nf | 8,192 | nf | nf | nf | out; fail: engine |
| jina-embeddings-v3 | 2024-09-05 | CC-BY-NC-4.0 | — | 0.57B | — | — | — | — | — | out; fail: license |
| embeddinggemma-300m | 2025-07-17 | Gemma terms (gated) | — | 0.30B | — | — | — | — | — | fail: license |

⁶ Card: "MTEB v2 Score", "state-of-the-art results on the Multilingual MTEB v2 ... as of the release date"; per-type
scores nf. ⁷ Card gives "MTEB ML Retrieval (18)" 65.2, a different task subset. ⁸ From the Qwen3-Embedding card
table, "retrieved from MTEB online leaderboard on May 24th, 2025": a different leaderboard date than harrier's.

**12-month window:** best E = 69.0 (harrier) → floor 65.6 → Qwen3-VL-Embedding-2B (63.87 = 92.6%) fails →
**harrier-oss-v1-0.6b**.
**18-month window:** best E = 69.45 (Qwen3-Embedding-4B) → floor 66.0 → passes: 4B, harrier (99.4%); fails:
Qwen3-Embedding-0.6B (64.33 = 92.6%), VL-2B (92.0%). Cheapest = harrier (1.2 GB vs 8.0 GB) → **harrier-oss-v1-0.6b**.

| change | pick |
|---|---|
| floor 90% (18-month: 62.5) | Qwen3-Embedding-0.6B and harrier tie on cost (595.8M vs 596.0M parameters, same `Qwen3` 0.6B shape) → higher E → harrier |
| floor 80% | same tie → harrier |
| floor on the retrieval column (needs it: harrier drops out) | best 69.60 (4B) → floor 66.1 → VL-2B 67.12 passes, 0.6B 64.64 fails → Qwen3-VL-Embedding-2B (2.1B, cheaper than 4B) |

Reading: Qwen3-Embedding-0.6B is never the strict pick. Its defence is cost parity with the pick (same architecture,
size, SGLang path) and the measured co-location plan already built around it; swapping to harrier is a config change
(`config/models.yaml` entry) with the same memory split, worth one sidecar run after 25a.

## Sources (all read 2026-10-15)

Model cards (`https://huggingface.co/<id>`; README, `config.json`, and the HF API
`https://huggingface.co/api/models/<id>` for `createdAt`, license, downloads, likes, safetensors parameters):
Qwen/Qwen3-4B-Instruct-2507 · Qwen/Qwen3-30B-A3B-Instruct-2507 · Qwen/Qwen3.5-0.8B · Qwen/Qwen3.5-2B · Qwen/Qwen3.5-4B ·
Qwen/Qwen3.5-9B · Qwen/Qwen3.6-35B-A3B · google/gemma-4-E2B-it · google/gemma-4-E4B-it · google/gemma-4-12B-it ·
google/gemma-4-26B-A4B-it · mistralai/Ministral-3-3B-Instruct-2512 · mistralai/Ministral-3-8B-Instruct-2512 ·
mistralai/Ministral-3-14B-Instruct-2512 · ibm-granite/granite-4.1-3b · ibm-granite/granite-4.1-8b ·
ibm-granite/granite-4.2-3b · ibm-granite/granite-4.2-8b · ibm-granite/granite-4.0-micro · ibm-granite/granite-4.0-h-micro ·
ibm-granite/granite-4.0-h-tiny · Qwen/Qwen3-VL-4B-Instruct · allenai/Olmo-3-7B-Instruct ·
nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 · nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 · LiquidAI/LFM2.5-2.6B (+ its
`LICENSE`) · LiquidAI/LFM2.5-8B-A1B · HuggingFaceTB/SmolLM3-3B · openai/gpt-oss-20b · microsoft/Phi-4-mini-instruct ·
Qwen/Qwen3-Embedding-0.6B · Qwen/Qwen3-Embedding-4B · Qwen/Qwen3-VL-Embedding-2B · microsoft/harrier-oss-v1-0.6b ·
google/embeddinggemma-2 · google/embeddinggemma-300m · ibm-granite/granite-embedding-311m-multilingual-r2 ·
BAAI/bge-m3 · intfloat/multilingual-e5-large-instruct · Alibaba-NLP/gte-multilingual-base · jinaai/jina-embeddings-v3 ·
jinaai/jina-embeddings-v5-text-small · nvidia/Nemotron-3-Embed-1B-BF16 · LiquidAI/LFM2.5-Embedding-350M.

Other:
- Family listings: `https://huggingface.co/api/models?author=<org>&sort=createdAt&direction=-1&limit=400` (Qwen,
  google, meta-llama, mistralai, microsoft, ibm-granite, allenai, HuggingFaceTB, LiquidAI, nvidia, openai, BAAI,
  intfloat, Alibaba-NLP, jinaai).
- Qwen3 languages (119, incl. Vietnamese): https://qwenlm.github.io/blog/qwen3/
- HF download counting: https://huggingface.co/docs/hub/models-download-stats
- Licenses: https://www.apache.org/licenses/LICENSE-2.0 · https://ai.google.dev/gemma/docs/gemma_4_license ·
  https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-nemotron-open-model-license/
- SGLang 0.5.20 model classes: the `sglang==0.5.20` wheel from PyPI (`sglang/srt/models/*.py`, `EntryClass`;
  `sglang/srt/configs/mamba_utils.py` for the fp32 state default).
- Tried and not used: https://artificialanalysis.ai/models/qwen3-5-4b (index marked "Estimated", no per-benchmark
  scores on the page).

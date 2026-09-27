# Workload data sources

Everything here is downloaded by scripts into `data/` (git-ignored) and can be re-created.

## Prompt corpora (`python -m workloads.corpus` → `data/corpus/*.jsonl`)

**Published snapshot:** [hoangphu7122002ai/llm-serving-bench-data](https://huggingface.co/datasets/hoangphu7122002ai/llm-serving-bench-data)
(public, tag `v1`). Every machine should use it instead of rebuilding, so all runs share the same prompts:
`uv run python scripts/data_hub.py pull --tag v1` (no token needed) · rebuild + publish: `corpus.py`, then
`data_hub.py push --tag vN`.

Real text for token-exact prompts, one corpus per request class. Each is sampled from **many random positions**
(never "the first N rows") so topics and styles stay diverse.

| Class | Dataset | File / version | License | What we take |
|---|---|---|---|---|
| chat | [anon8231489123/ShareGPT_Vicuna_unfiltered](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered) | `ShareGPT_V3_unfiltered_cleaned_split.json` (673 MB) | Apache-2.0 on HF; content is user–ChatGPT conversations → research use only | non-empty user turns, random sample |
| rag | [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) | `20231101.en`, 6 random shards of 41, random 500-row windows | CC BY-SA 3.0 / GFDL | articles > 8k chars (≈ 2k+ tokens) as documents |
| code | [codeparrot/codeparrot-clean-valid](https://huggingface.co/datasets/codeparrot/codeparrot-clean-valid) | parquet `default/train/0`, random windows | per-file license; **only MIT / Apache-2.0 / BSD / ISC kept** | Python files ≥ 20 lines |
| code (instructions) | [sahil2801/CodeAlpaca-20k](https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k) | `code_alpaca_20k.json` | CC BY 4.0 | instruction strings |

Known limits: code is Python only; chat is ShareGPT's language mix (mostly English).

## Traces (planned — trace analysis, G1)

| Trace | Why |
|---|---|
| Azure LLM Inference Trace 2024 | timestamps + token counts at scale (chat, code): lengths, daily cycle, peak factor |
| BurstGPT | bursty arrivals, chat vs API |
| ShareGPT (same file as above) | multi-turn structure: turns per session, context growth |

Exact URLs, versions and licenses are recorded here when the download scripts are added.

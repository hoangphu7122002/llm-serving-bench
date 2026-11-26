# Quality pack — comparing quantized engines (bf16 vs FP8 vs INT4)

A per-class quality check on a **held-out part of our own corpus**, so "the quantized engine is as good" is
measured on the same kind of text the load tests send. Two steps:

```
GPU (engine running)                                   CPU (anywhere, later)
make quality ARGS="pack --url URL --label bf16 \       make quality ARGS="score --raw-dir results/q \
     --out results/q/bf16.jsonl"                            --reference bf16 --out results/q/quality.md"
   → raw answers only, one .jsonl per engine              → quality.json (numbers) + quality.md (table)
```

`pack` options: `--n 50` (tasks per kind), `--seed 0`, `--concurrency 16`, `--model default`. `score`
rebuilds the same tasks (same corpus part, `n`, `seed` — read from the raw files unless given) and scores
every `*.jsonl` of the directory; the label comes from each file's `meta` line.

## Ground truth: the held-out corpus

`workload.corpus.domain.split`: a text is **held out** when `sha1(text) % 10 == 0` (~10 % of every class).
Load tests use `load_corpus(part="load")`, quality checks `part="eval"` — the two never overlap, and the split
needs no stored index (the HF data tag `v1` fixes the texts). Each task takes its truth from the data itself
(`src/quality/domain/tasks.py`), so most metrics score an engine on its own, not only against bf16.

## Metrics

| class | metric | task | what it means |
|---|---|---|---|
| chat / rag / code | **acc %** | lm | next-token accuracy: share of prompt positions where the engine's top-1 token is the real next token (prompt logprobs over ~400 tokens of real text, summed over all texts of the class) |
| chat / rag / code | **PPL** | lm | perplexity of the same real text, `exp(−Σ logprob / n)` — the most sensitive sign of damaged weights |
| chat | **agree %** | chat | share of greedy answers to held-out user messages with ROUGE-L ≥ 0.8 vs the reference engine's answer |
| chat | **div (words)** | chat | median index of the first word where the answer leaves the reference's (higher = later = better) |
| rag | **needle %** | needle | a Wikipedia window (1.5k–5k tokens) with `The secret code is X.` inserted at a sentence boundary; the answer contains X |
| rag | **quote %** | quote | "quote the sentence containing <word>" (a word that appears once in the window); the answer contains that sentence (or ROUGE-L ≥ 0.9) |
| code | **line exact %** | code_line | given the first k lines of a real Python file, the predicted line k+1 equals the real one (outer spaces ignored) |
| code | **line valid %** | code_line | the file still parses with line k+1 replaced by the prediction |
| code | **instr valid %** | code_instr | the ```python block answering a held-out CodeAlpaca instruction parses |
| all | **repetitive %** | every generated answer | degenerate loops: fewer than half of the word 4-grams are distinct |
| all | **errors** | every task | requests that failed (they count as misses in every rate) |

Every request is greedy (`temperature 0`), so two runs of the same engine give the same answers; run-to-run
noise is batching nondeterminism only (cf. the kl noise floor).

## Thresholds (proposal, vs the bf16 reference)

| metric | a candidate passes if |
|---|---|
| next-token acc. (each class) | ≥ reference − 1 pt |
| PPL (each class) | ≤ reference + 3 % |
| chat agreement | **info only** (never fails): exact greedy text vs bf16 — bf16-noise itself 68 %, FP8 12 % with acc / PPL ≈ bf16 (note 07) |
| needle | ≥ reference − 2 pts |
| quote | ≥ reference − 3 pts |
| code_line exact | ≥ reference − 3 pts |
| valid syntax (line and instr) | ≥ reference − 2 pts |

`quality.md` prints the delta of every metric vs the reference (points for rates, % for PPL) under the table.
The thresholds are applied by `quality.domain.score.passes_gate(scores, label, reference, noise)` (GPU session 4
writes `quality_gate.json` with it): with a `noise` label (bf16 with the other attention kernel), a tolerance is
widened to the noise floor's own deviation where that is larger — a candidate is never asked to be closer to bf16
than bf16 is to itself. A drop on a task rate (needle, quote, code line / instr) also allows one standard error of
the difference of two rates on n tasks each, 100·√(2p(1−p)/n) (`<metric>_n` in the scores; ~5–7 pt at n = 50–100):
a 2–4 task difference is sampling noise. Metrics not measured (NaN) are skipped and listed in the reasons.

## Answers saved under load (`make answers`)

Load tests (probe and capacity) save every streamed answer (`levels/<level>.answers.parquet`: user, klass,
turn, prompt_sha, out_tok, status, answer, in_window) — every request of the level, warm-up included
(`in_window` = sent inside the measurement window, the rows of the timing parquet), so configs share more
`prompt_sha` and agreement has more pairs — and a greedy canary prompt sent every `canary.every_s`
(`levels/<level>.canary.jsonl`). `cli.answers` (`src/quality/domain/load_checks.py`) turns them into one table,
rows = config × level × class (probe: `<variant>` × `C=<c>`; capacity: run dir × `U=<u>`):

| column | meaning |
|---|---|
| valid % | status ok, non-empty, no U+FFFD (broken UTF-8 / detokenizer) |
| repetitive % | degenerate loops (same rule as above) |
| agree % | prompts answered by this config and the `--reference` (same `prompt_sha`): ROUGE-L ≥ 0.8 |
| divergence | median first diverging word vs the reference |
| canary identical % | share of canary answers equal to the most common one — greedy, so < 100 % means the engine returned different numbers under load (batching, prefix cache, HiCache) |

`--reference` is a variant / run name (all its levels pooled) or one level (`U=1`, `base_C=1`). Agreement only
means something when the load used `temperature 0`; the canary always does.

## Where the files live and how to score

From GPU session #4 the raw files (`quality/raw/*.jsonl`, `*.answers.parquet`, `*.canary.jsonl`) are not in git:
they are in the HF runs repo `hoangphu7122002ai/llm-serving-bench-runs` under `runs/<name>/`
(`scripts/data/data_hub.py push-run`; `<session>/HF.txt` points there). Score without a GPU:

```bash
modal run scripts/vendors/modal/app.py::score --session runs/<name> --reference base   # pull → score → push reports
# or on the laptop:
make runs-pull SESSION=runs/<name> ARGS="--include 'quality/raw/*' '*.answers.parquet' '*.canary.jsonl'"
make quality ARGS="score --raw-dir results/runs/<name>/quality/raw --out results/runs/<name>/report/quality.md"
make answers RUN=results/runs/<name> ARGS="--reference base"
```

## Another engine (vLLM)

`pack` takes `--api sglang|vllm` (default `sglang`, raw files unchanged). vLLM has no `/generate`, so `lm` and `code_line` go to
`POST /v1/completions` instead; chat kinds are the same on both. Rows have the same format, so `score` cannot tell the engines apart
(a vLLM raw file only adds `"api": "vllm"` to its meta line).

| task | SGLang | vLLM |
|---|---|---|
| lm | `/generate` `return_logprob`, `logprob_start_len: 0`, `top_logprobs_num: 1` | `/v1/completions` `prompt_logprobs: 1`, `max_tokens: 1` |
| code_line | `/generate` `stop: ["\n"]` | `/v1/completions` `stop: ["\n"]` |

vLLM's `prompt_logprobs[i]` = `{token_id: {logprob, rank, decoded_token}}`: the real token, plus the top-1 when it is another one. The real
token is the entry with the highest rank, a hit = its rank is 1 (position 0 is `null`). A server without it gives `errors` on the lm tasks.

Plan `quality-vllm` (GPU session #11a, ~25 min L4) measures ONE label, `vllm-fp8` (Qwen3-4B-Instruct-2507-FP8 + FP8 KV +
`--linear-backend triton`, preset `vllm-default`), and **reuses** the others (`REUSE_FROM`, reuse.json): bf16 + SGLang fp8 from #4c
(`20261009-1555_session4c_int4`), bf16-noise from #4 (`20261009-1254_session4_quant-cache`; #4's own bf16 is unusable: OOM, 353 of 450 tasks
failed). `configs/experiments/quality-vllm.yaml` fixes n 50 / seed 0 / concurrency 16 = the meta line of those files; `steps reuse` rejects other
n / seed and `steps quality-check` stops the step before staging the venv (no GPU cost) if a reused file is missing, has another n / seed / task
count, or > 5 % failed tasks. Then `score --reference bf16` and the gate judge `vllm-fp8` like `fp8`: same thresholds, widened by bf16-noise.
The raw files are git-ignored: on the Studio they survive the PULL step (`reset --hard` rewrites tracked paths only); else
`make runs-pull SESSION=runs/<name> ARGS="--include 'quality/raw/*'"`. The KV scale warning of vLLM (`Using KV cache scaling factor 1.0`) is what this measures.

## SGLang API assumptions (check against the installed version)

- `POST /generate` with `return_logprob: true, logprob_start_len: 0, top_logprobs_num: 1` returns
  `meta_info.input_token_logprobs = [[logprob, token_id, text], …]` (first logprob `None`) and
  `meta_info.input_top_logprobs = [[[logprob, token_id, text], …] | None, …]`.
- `POST /generate` with `sampling_params.stop: ["\n"]` returns the raw completion in `text`, without the stop.
- Chat kinds use the OpenAI-compatible `POST /v1/chat/completions` (non-stream).

Tests run against `tests/fakes/fake_engine.py`, which mimics these formats; `--quality-noise p` makes a worse
"candidate" (`tests/integration/quality/test_pack.py`).

# llm-serving-bench

**Find out how many concurrent users one, two or four L4 GPUs can serve Qwen3-4B at a latency target, and which serving configuration gets you there.**

| Layout (Qwen3-4B-Instruct-2507, L4) | Standard tier holds at | Relaxed tier holds at | Strict tier |
|---|---|---|---|
| 1 x L4 | ~225 users (borderline, 0.906 ± 0.017, 3 seeds) | 260 | never |
| 2 x L4, length-aware routing | 640 | 800 | never |
| 4 x L4, 2 long + 2 short | 1,200 | 1,800 (the last level run) | never |

<sub>From [docs/results/final-capacity-summary.md](docs/results/final-capacity-summary.md), where every number points to a cell of [results-slo-table.md](docs/results/results-slo-table.md). Config of every row: SGLang, FP8 weights and FP8 KV cache, chunked prefill 256, flashinfer, mixed chunk. Standard tier = TTFT 1 s and TPOT 50 ms, at least 90% of requests meeting both.</sub>

## What and why

Big Data course project (HCMUT, HK1 2026-2027), solo. A company hands over **Qwen3-4B-Instruct-2507** and **2-4 NVIDIA L4 GPUs** for an internal-assistant workload. The question: how many concurrent users at a service-level objective (SLO), with which configuration, without losing answer quality?

LLM serving has two phases. **Prefill** reads the whole prompt and builds the KV cache (compute-bound). **Decode** generates one token at a time and re-reads the KV cache (memory-bandwidth-bound). Every experiment is read through that split. Traffic comes from public traces (Azure LLM traces, BurstGPT, ShareGPT). The brief names **SGLang**, **TensorRT-LLM** and **Triton Inference Server**; the configs also include **vLLM**. SGLang is the engine behind the headline numbers.

It is a study with a measurement harness, not a product. The serving endpoint under `src/serve/` is a side build on top of the findings.

## Features

| Feature | What you get |
|---|---|
| **Paper model** | `make predict` gives users per SLO tier from KV bytes per token, a roofline and Little's law, before any GPU is used. |
| **Closed-loop user simulator** | Each simulated user sends, streams the answer, thinks, then sends again. Per-token timestamps give TTFT, TPOT, ITL and the share of requests meeting the SLO. |
| **Capacity search** | Doubles the user count, then bisects (5% resolution) to the highest pass per SLO tier. Pass rule: mean minus sd >= 0.90 over 3 seeds. |
| **Resumable runs** | One YAML per experiment; `make run EXP=... ARGS="--run-dir ..."` resumes. Run folders keep the command, git state and environment. |
| **Quality guardrail** | Top-k logprob KL against bf16 (with a bf16-vs-bf16 noise floor) and GSM8K, so an optimization cannot quietly cost accuracy. |
| **Length-aware router** | `make route` fronts several engines with a policy such as `least_loaded`; short prompts no longer wait behind long ones. |
| **GPU sessions as plans** | `make session PLAN=...` runs a named plan on a vendor (Lightning, Modal, dynamo) and pushes outputs to a Hugging Face runs repo. `make dry` rehearses it on the laptop with a fake engine. |
| **Serving endpoint** | `src/serve/`: an OpenAI-style gateway with API keys, fair share, queueing with deadlines, batch API and a scaler. Own venv, `make serve-*`. |
| **Report and slides** | LaTeX report in [`docs/report/`](docs/report), Marp decks in [`docs/slides/`](docs/slides). |

## Quickstart

Needs Python 3.12+ and [uv](https://docs.astral.sh/uv/). Everything below runs on a laptop with no GPU.

```bash
git clone git@github.com:hoangphu7122002/llm-serving-bench.git
cd llm-serving-bench
cp .env.example .env          # fill in keys; never commit .env
make setup                    # uv sync
make test                     # unit tests + architecture rules, no GPU, no network
make data-pull                # the published prompt corpus + traces (DATA_TAG=v2), no token needed
make predict ARGS="--model qwen3-4b-fp8 --kv-dtype fp8"   # paper-model users per SLO tier
```

GPU work is costly and goes through a Lightning Studio or Modal. Read [docs/ops/runbook-gpu-session.md](docs/ops/runbook-gpu-session.md) first, and always `make studio-stop` at the end.

## How it works

<p align="center"><img src="docs/assets/benchmark.png" alt="Workload spec, prompts and user simulator drive an engine on 1-4 L4; per-token timings give the SLO share, and a capacity search finds max users per tier" width="100%"></p>
<sub>Drawn by docs/assets/make_figures.py (needs Google Chrome).</sub>

From concurrent requests C to users U: one user occupies the GPU only while waiting for the answer R, not while reading and thinking Z. So U = C x (R + Z) / R, for example 30 x 40 / 10 = 120 users (worked example from [docs/reference/architecture.md](docs/reference/architecture.md)).

## Architecture

<p align="center"><img src="docs/serve/figures/serve-aws-color.png" alt="Serving endpoint on AWS: apps call the llmep-gateway Lambda, which takes a slot in DynamoDB and streams from Modal L4 replicas running SGLang Qwen3-4B; an EventBridge-driven scaler sets replicas; batch jobs go through SQS to a worker; CloudWatch and SNS alert the operator" width="100%"></p>
<sub>The serving endpoint as deployed (AWS ap-southeast-1 + Modal). Drawn by [`docs/serve/figures/src/make_aws_figs.py`](docs/serve/figures/src/make_aws_figs.py).</sub>

| Layer | Stack |
|---|---|
| Study code | Python 3.12+, `PYTHONPATH=src`, not installed as a package; `src/{cli,workload,predict,measure,quality,report,gateway,shared}` |
| Engines | SGLang (default), vLLM, TensorRT-LLM, dynamo-vllm: configs in `configs/engines/` |
| GPU vendors | Lightning Studio, Modal, dynamo, run from `src/ops/`; science code never imports `ops` |
| Data | polars, huggingface_hub, matplotlib (group `data`); tokenizers, httpx, nvidia-ml-py (group `bench`) |
| Serving endpoint | `src/serve/{core,adapters,apps}` with its own venv `.venv-serve`; the benchmark never imports `serve` |
| Docs | LaTeX report, Marp slides |

Layer rules are enforced by `tests/test_architecture.py`, which also proves it rejects violations.

## What the study found

All measured, from [final-capacity-summary.md](docs/results/final-capacity-summary.md).

- **Scaling is close to linear.** 2 x L4 gives 2.5-2.8x the 1 x L4 edge (routing by prompt length makes it more than 2x). 4 x L4 gives 1.9x the 2 x L4 edge. A user is not cheaper after 2 GPUs.
- **Strict never passes**, on any layout: about 29% of prompts are >= 3000 tokens and their prefill alone exceeds 0.5 s (ceiling ~0.71).
- **Cost:** at 0.80 USD per L4-hour (GPU only, assumed) the standard edge gives 281 / 400 / 375 users per USD-hour for 1 / 2 / 4 L4. With CPU and RAM (1.12 USD) it is 201 / 286 / 268.
- **Baseline:** bf16 on 1 x L4 held 16 users (standard) and 28 (relaxed) on the synthetic workload.
- **Paper model** is 17 to 24 times too optimistic on L4 layouts, and 11 to 13 times on L40S.
- **What did not help:** TP=2 (PCIe), PD split (2P+2D), sticky prefix routing, threshold 4000, admission control, TRT-LLM (standard 0.67; fails on one L4 even with a token budget of 2,048), MoE 30B-A3B.
- **Open:** the 1 x L4 edge between 225 and 260, and the 4 x L4 edge between 1,200 and 1,500 (one seed above 1,200).

<details><summary><b>All commands</b></summary>

```bash
make                # list everything
make test           # unit + architecture, fast
make ci             # lint + every test; only before a GPU session
make predict        # paper-model users per SLO tier
make run EXP=configs/experiments/<x>.yaml      # one capacity experiment
make capacity EXP=...                          # capacity in requests C, users by Little's law
make probe EXP=...  # compare engine variants at fixed concurrency
make winner RUN=results/<probe run>
make answers RUN=...   # quality of answers streamed in load tests
make quality ARGS="kl --reference URL --candidate URL"
make traces         # download request traces (~2 GB once)
make analysis STEP=lengths
make kv-reuse ARGS="check|grid"                # KV-reuse simulation (CPU)
make session VENDOR=lightning PLAN=<plan> SESSION_NO=N ID=...   # costs credits
make dry PLAN=... SESSION_NO=N                 # rehearse on the laptop
make report SESSION=results/runs/<id>_session<N>_<plan>
make runs-push / runs-pull SESSION=...         # HF runs repo
make slides         # Marp decks (needs Node, Chrome)
make serve-setup / serve-test / serve-lint     # the serving endpoint
```

</details>

<details><summary><b>Report status</b></summary>

All ten chapters, the abstract and the appendix are written; the PDF is [`docs/report/main.pdf`](docs/report/main.pdf) (229 pages at the last recorded build, 2026-11-01). Open items are in [`docs/report/STATUS.md`](docs/report/STATUS.md): bibliography entries to verify, acknowledgements, and values whose raw files live only on Hugging Face. Course dates from [AGENTS.md](AGENTS.md): slides due 08/11, report and seminar due 12/12.

</details>

## Project layout

| Path | What's there |
|---|---|
| [`src/`](src) | all code; map in [`src/README.md`](src/README.md). `cli/` is the entrypoint per make command |
| [`src/workload/`](src/workload) | what users send: traces, analysis, corpus, spec |
| [`src/predict/`](src/predict) / [`src/measure/`](src/measure) / [`src/quality/`](src/quality) | paper model, real measurement, quality guardrail |
| [`src/gateway/`](src/gateway) | replica router policies and proxy |
| [`src/ops/`](src/ops) | GPU vendors and endpoint deploy scripts |
| [`src/serve/`](src/serve) | the serving endpoint ([README](src/serve/README.md)) |
| [`configs/`](configs) | what to run: base, experiments, plans by family, engines, workloads, hardware, models, SLO |
| [`docker/`](docker) | endpoint Dockerfile, compose files, `serve.mk` |
| [`scripts/`](scripts) | data hub, CPU analyses, GPU session steps, endpoint checks |
| [`tests/`](tests) | unit, integration, fakes, architecture rules, serve suite |
| [`results/`](results) | run outputs (light files; heavy ones in the HF runs repo) |
| [`docs/`](docs) | GLOSSARY, CHANGELOG (study journal), ADRs, plan, reference, notes, ops, results tables, report, slides |

Older paths from the 2026-11-26 reorganisation are mapped in [`docs/MOVED.md`](docs/MOVED.md). Start any task from [AGENTS.md](AGENTS.md) and the [GLOSSARY](docs/GLOSSARY.md).

## License

No license has been chosen yet, so all rights are reserved by default.

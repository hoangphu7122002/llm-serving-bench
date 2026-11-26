# LLM Serving Bench — a Prefill–Decode Perspective

Big Data course project (HCMUT, HK1 2026–2027). We benchmark and optimize LLM serving systems — **SGLang**,
**TensorRT-LLM**, **Triton Inference Server** — by looking at the two inference phases:

- **Prefill**: read the whole prompt at once, build the KV cache → compute-bound.
- **Decode**: generate one token at a time, re-reading the KV cache → memory-bandwidth-bound.

Realistic traffic comes from large public workload traces (Azure LLM traces, BurstGPT, ShareGPT).
Terms are defined in [docs/GLOSSARY.md](docs/GLOSSARY.md); scope and experiments in [docs/reference/project-brief.md](docs/reference/project-brief.md).

## Start here
| Read | For |
|---|---|
| [docs/GLOSSARY.md](docs/GLOSSARY.md) | the vocabulary |
| [AGENTS.md](AGENTS.md) | **start here** — what to read for each task, layout, rules, commands |
| [docs/plan/roadmap.md](docs/plan/roadmap.md) | the plan: scenario, techniques, schedule, extensions |
| [docs/reference/project-brief.md](docs/reference/project-brief.md) | course context, metrics, experiments |
| [docs/reference/structure.md](docs/reference/structure.md) | what lives where in this repo |
| [docs/reference/architecture.md](docs/reference/architecture.md) | the system and how we measure it (diagrams) |
| [docs/ops/runbook-gpu-session.md](docs/ops/runbook-gpu-session.md) | GPU sessions, prices, cost rules |
| [docs/notes/](docs/notes) | learning journal, in order |

## Setup (laptop)
```bash
cp .env.example .env          # fill in keys
make setup                    # uv sync
make studio-status            # verifies Lightning access
```

## A GPU session
See [docs/ops/runbook-gpu-session.md](docs/ops/runbook-gpu-session.md). Always stop the Studio at the end.

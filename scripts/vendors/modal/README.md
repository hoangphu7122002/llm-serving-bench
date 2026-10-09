# vendor: modal (serverless containers)

**What:** the same plan driver in a container (SGLang venv + bench venv in the image; models and results in Volumes).
**Cost:** L4 $0.80/h + CPU/RAM, per second; $30/month credit, spend limit $0. The function timeout (`--hours`) ends
the container, so billing always stops.
**When to use:** multi-GPU (`--gpu L4:2`, `L4:4`) and CPU scoring; no persistent disk to pay for.

```
python scripts/vendors/modal/cli.py <verb>          (or make session|score VENDOR=modal)
  setup [--models qwen3-4b,qwen3-4b-fp8]          models → Volume bench-models (CPU, once)
  check [--gpu L4]                                GPU, versions, flags (~1 min)
  session --plan P --session N --id ID [--gpu L4:2] [--hours 3]
                                                  run_plan.sh <plan> → Volume bench-results runs/<id>_session<N>_<plan>
  status                                          modal app list
  stop                                            modal app stop llm-serving-bench
  score --run NAME [--reference base]    CPU: pull from the HF runs repo, score, push reports
```

`-n` prints the commands only. Internals: `app.py` (image, volumes, entrypoints) · `sglang-requirements.txt`
(exact Studio freeze). Runbook: `docs/ops/runbook-gpu-session-modal.md`.

# vendor: modal (serverless containers)

**What:** the same plan driver in a container (SGLang + vLLM venvs + bench venv in the image; models and results in Volumes).
**Cost:** L4 $0.80/h + CPU/RAM, per second; $30/month credit, spend limit $0. The function timeout (`--hours`) ends
the container, so billing always stops.
**When to use:** multi-GPU (`--gpu L4:2`, `L4:4`) and CPU scoring; no persistent disk to pay for.

```
python scripts/vendors/modal/cli.py <verb>          (or make session|score VENDOR=modal)
  setup [--models qwen3-4b,qwen3-4b-fp8]          models → Volume bench-models (CPU, once)
  check [--gpu L4] [--engine sglang|vllm|all]     GPU, versions, flags (~1 min)
  session --plan P --session N --id ID [--gpu L4:2|L40S] [--hours 3] [--env KEY=VALUE …]
                                                  run_plan.sh <plan> → Volume bench-results runs/<id>_session<N>_<plan>
  status                                          modal app list
  stop                                            modal app stop llm-serving-bench
  score --run NAME [--reference base]    CPU: pull from the HF runs repo, score, push reports
```

`-n` prints the commands only. Internals: `app.py` (image, volumes, entrypoints) · `sglang-requirements.txt`
(exact Studio freeze) · `vllm-requirements.txt` (vllm 0.30.0, torch 2.13.0; `uv pip compile`, header says how).
Plans with `VALIDATE_ENGINE=vllm-default` run in `/opt/vllm` (`engine_python` in `scripts/ops/steps/_lib.sh` reads
`ENGINE_PYTHON_<KIND>`); the Volume `bench-cache` keeps FlashInfer / Triton / torch.compile caches. Runbook: `docs/ops/runbook-gpu-session-modal.md`.
`--gpu L4:2` (plans `two-l4-*`, note 16): CPU / RAM scale with the GPU count (8 cores, 32 GB), `BENCH_GPU_COUNT` is set; the
replica router runs in the bench venv (stdlib + httpx), so the image is unchanged. PD disaggregation (`two-l4-pd`, note 17)
adds `mooncake-transfer-engine` to the SGLang venv (end of `sglang-requirements.txt`): the image is rebuilt once.

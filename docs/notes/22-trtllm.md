# 22 — TensorRT-LLM on one L4: research, design, risks, decision gate

**Result (2026-10-14, plan 19b on Modal, 1 x L4, 1 seed):** standard 0.667 at U=260 and 0.672 at U=320 (vLLM at 320: 0.861); the gate of §6 was not met, so TRT-LLM on L4 stopped with no capacity search (CHANGELOG, 19b entry). The rest of this note is the preparation written on 2026-10-13.

Status 2026-10-13 (before the run): code + plan `trtllm-l4-screen` (#19a) ready; nothing ran on a GPU and no image was built.
Gate first: image / setup check (§4).

Question: vLLM 0.30.0 (FP8 + FP8 KV, triton linear backend, token budget 256) and SGLang are the same within
noise on one L4 (note 15: standard 0.861 ± 0.045 at U 320 / 0.886 ± 0.021 at U 260). Does NVIDIA's own engine
do clearly better on the same trace and SLOs (`config/slo.yaml`)?

Legend: every claim has its source; **UNVERIFIED** = not confirmed in a primary source (or only in another
version's docs). Checked 2026-10-13.

## 1. Research findings

### Versions and install

| item | finding | source |
|---|---|---|
| latest stable | 1.2.1 (2026-04-20); 1.2.0 (2026-03-12) | https://pypi.org/project/tensorrt-llm/ |
| latest rc | 1.3.0rc29 (2026-09-29) | same + https://api.github.com/repos/NVIDIA/TensorRT-LLM/releases |
| NGC image | `nvcr.io/nvidia/tensorrt-llm/release:1.3.0rc29` (named in the container docs); `release:1.2.1` UNVERIFIED | https://nvidia.github.io/TensorRT-LLM/installation/containers.html · https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tensorrt-llm/containers/release/tags |
| pip (no docker) | Ubuntu 24.04 + Python 3.12 tested; `pip install torch==2.10.0 --index-url …/cu130`, `apt install libopenmpi-dev`, then `pip install tensorrt_llm` (plain PyPI); CUDA toolkit 13.1 (+ `cuda-compat-13-1` depending on the driver) | https://nvidia.github.io/TensorRT-LLM/installation/linux.html (rc29 docs) |
| pip pitfall | pip may swap torch for a cu128 build → pin torch as a constraint | same page |
| 1.2.1's torch / CUDA pins | UNVERIFIED (only the rc29 docs were read) | — |
| minimum driver | UNVERIFIED (CUDA 13.x usually needs R580+) | — |

Chosen: **1.3.0rc29** on both vendors (the version whose docs, pins and NGC tag were all found). It is an rc:
TRT-LLM's main line ships as rcs; 1.2.1 is six months older. Not a project pin yet (AGENTS.md "ask before
changing pinned deps"): `TRTLLM_VERSION` / `TRTLLM_TAG` are trial values.

### Serving

| item | finding | source |
|---|---|---|
| backend | `trtllm-serve` defaults to the PyTorch backend; `--backend` deprecated; `trtllm-build` engines = legacy path | https://nvidia.github.io/TensorRT-LLM/commands/trtllm-serve/trtllm-serve.html |
| entry point | `trtllm-serve = tensorrt_llm.commands.serve:main`; `main` is a DefaultGroup routing to `serve`; module ends with `if __name__ == "__main__": main()` → `python -m tensorrt_llm.commands.serve serve <model>` | https://github.com/NVIDIA/TensorRT-LLM/blob/main/setup.py · https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/commands/serve.py (main branch; rc29 UNVERIFIED) |
| flags | `--host --port --max_batch_size --max_num_tokens --max_seq_len --free_gpu_memory_fraction` (alias `--kv_cache_free_gpu_memory_fraction`) `--config` (alias `--extra_llm_api_options`) `--served_model_name --tp_size`; CLI beats the YAML | serve.py (main) + trtllm-serve docs |
| YAML keys | `enable_chunked_prefill`, `max_num_tokens`, `kv_cache_config.{dtype, enable_block_reuse, free_gpu_memory_fraction}`, `cuda_graph_config.{batch_sizes, max_batch_size, enable_padding}` | https://nvidia.github.io/TensorRT-LLM/llm-api/reference.html (accepted by trtllm-serve's YAML: plausible, UNVERIFIED) |
| Qwen3 dense | `Qwen3ForCausalLM` listed for the PyTorch backend (example Qwen3-8B); 4B-2507 = same architecture (UNVERIFIED by name) | https://nvidia.github.io/TensorRT-LLM/models/supported-models.html |
| `max_num_tokens` | per-iteration token budget, generation tokens first then context chunks = vLLM `max-num-batched-tokens`; default 8192; docs recommend chunked prefill | https://nvidia.github.io/TensorRT-LLM/performance/performance-tuning-guide/tuning-max-batch-size-and-max-num-tokens.html |
| in-flight batching | default scheduler behaviour (no explicit statement found: UNVERIFIED wording) | — |
| KV block reuse | on by default; `free_gpu_memory_fraction` default 0.9 (of FREE memory after the model); `dtype` default auto | https://nvidia.github.io/TensorRT-LLM/features/kvcache.html |

### FP8 on Ada (sm89) — the main technical risk

- Quantization matrix: sm89 = FP8 **per-tensor** + FP8 KV cache; **no FP8 block scaling** (listed for sm90 / sm100
  only). https://nvidia.github.io/TensorRT-LLM/features/quantization.html
- But 0.21.0 release notes: "Added FP8 block-scale GEMM support on SM89".
  https://nvidia.github.io/TensorRT-LLM/0.21.0/release-notes.html — the two conflict.
- `Qwen/Qwen3-4B-Instruct-2507-FP8` is block FP8 (128 × 128) — what vLLM / SGLang serve (note 09).
  → It may not load (or may fall back to a slow path) on the L4. **Tried, not assumed**: the smoke step starts
  it first and falls back to bf16 weights (+ FP8 KV) if it fails.
- Clean FP8 path: per-tensor FP8 from NVIDIA ModelOpt (`examples/llm_ptq`, `--quant fp8`); ModelOpt checkpoints load
  directly. Not in this PR (an extra 8 GB download + a quantization run = a decision for the owner, §6).
- No online FP8 quantization option found (UNVERIFIED).

### OpenAI endpoint vs our client (`measure/adapters/client.py`)

| our client needs | TRT-LLM | source |
|---|---|---|
| `/v1/chat/completions` streaming, `/health`, `/v1/models` | yes (also `/metrics` with `enable_iter_perf_stats`, `/version`) | trtllm-serve docs |
| `stream_options.include_usage` | `StreamOptions.include_usage` (default True), only with `stream: true` | https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/serve/openai_protocol.py |
| `ignore_eos`, `min_tokens` (exact output length) | both fields exist on ChatCompletionRequest | same file |
| `model: "default"` | `model` is not checked against the served name; `--served_model_name default` set anyway | same file + serve.py |
| `usage.prompt_tokens_details.cached_tokens` (prefix hit) | field exists, **default 0**; whether it is filled with real hits is UNVERIFIED → prefix-hit column may read 0 | same file |

### Vendors

- Modal: official examples use an `nvidia/cuda` base + OpenMPI + `pip install tensorrt_llm`
  (https://modal.com/docs/examples/trtllm_llama). No example with the NGC image found (UNVERIFIED that
  `from_registry` on it works as is: Modal needs a `python` on PATH to install its client).
- gVisor (Modal's sandbox): no report found about MPI / `/dev/shm` with TRT-LLM (UNVERIFIED). Relevant because
  note 19 saw UCX fail under gVisor (`scandir(/sys/class/net)`); one GPU needs no NCCL / UCX, but TRT-LLM still
  initialises MPI. `check --engine trtllm` prints `/dev/shm`.
- Known issues on L4 / sm89: none found in two GitHub searches (UNVERIFIED that none exist); rc24 notes mention new
  Ada (Marlin NVFP4) paths: Ada kernels are still moving.
  https://newreleases.io/project/github/NVIDIA/TensorRT-LLM/release/v1.3.0rc24

## 2. Design

```
 plan trtllm-l4-screen (#19a)          same harness as #12a / #12b
 ┌────────┐   ┌─────────────────────┐   ┌───────────────────────────────┐   ┌────────┬──────┐
 │ record │ → │ smoke               │ → │ validate (VALIDATE_ENGINE =   │ → │ report │ push │
 │ import │   │ FP8 ckpt → bf16     │   │ trtllm-default, U 260 + 320,  │   └────────┴──────┘
 │ --help │   │ 1 chat + 1×256 tok  │   │ seed 1, 10 min each, #4 cfg)  │
 └────────┘   │ smoke.json (base)   │──▶│ reads smoke.json: skip / base │
              └─────────────────────┘   └───────────────────────────────┘
```

- Engine kind `trtllm` (`src/measure/adapters/engine.py`): `python -m tensorrt_llm.commands.serve serve <model>
  --host --port <flags>`; flags keep underscores; the preset's `llm_api_options` → YAML next to the server log
  (`<log>.trtllm-options.yaml`) → `--extra_llm_api_options`; an `llm_api_options` dict in `engine_args`
  deep-merges over it. Health = `/health`, readiness = the existing `wait_ready` poll.
- Preset `config/engines/trtllm-default.yaml` mirrors vLLM: `max_num_tokens 256` + chunked prefill, FP8 KV,
  block reuse, `max_seq_len 32768`, `max_batch_size 256`, CUDA graphs with padding, served name `default`.
  Known difference: `free_gpu_memory_fraction 0.85` is of the FREE memory after the model, not of the GPU.
- Steps: `record` gets a TensorRT-LLM branch (only when VALIDATE_ENGINE's kind is trtllm): versions, import,
  `serve --help` flag check. New `smoke` step (`scripts/steps/smoke.sh`, `plan_steps.py smoke`): models in order
  until one answers; one chat; one streamed 256-token request alone → TTFT / TPOT, `out_tokens` (ignore_eos
  honoured?), `cached_tok`. `validate` reads `smoke.json` only if it exists: `ok false` → skip (no 15-min cold
  start for nothing); fallback → the bf16 model via the existing `--base` overrides. `cleanup_engines` kills a
  leftover TRT-LLM server.
- Lightning (no docker): `ENGINE=trtllm SLIM=1 bash scripts/vendors/lightning/setup_studio.sh` builds
  `~/venvs/trtllm` (uv python 3.12, torch 2.10.0 cu130 then `tensorrt_llm==1.3.0rc29` with torch as a constraint,
  `libopenmpi-dev` via sudo apt) + `~/cache/trtllm-venv.tar.zst`; staged by `stage_env.sh ENGINE=trtllm` like vLLM.
  Separate stage: a failed install prints `trtllm install FAILED`, exits 3, packs nothing; sglang / vllm untouched.
- Modal (docker): a SEPARATE image `nvcr.io/nvidia/tensorrt-llm/release:1.3.0rc29` + uv + bench venv + the same
  repo mounts, function `gpu_run_trtllm`. Both exist only when `BENCH_TRTLLM=1` — set by
  `cli.py check --engine trtllm` / `cli.py session … --image trtllm`, and inside that image. Every other
  `modal run` never pulls or builds it, so a bad tag cannot break existing plans. Layers after the base end in
  `|| echo … FAILED` (the nixl pattern); no `LD_LIBRARY_PATH` override (the NGC image sets its own).

## 3. Compared with

| | vLLM #12b | SGLang #12a | TRT-LLM #19a |
|---|---|---|---|
| weights | FP8 block (triton GEMM) | FP8 block | FP8 block if it starts, else bf16 |
| KV | FP8 e4m3 | FP8 e4m3 | FP8 |
| budget / chunk | 256 | chunk 256 | `max_num_tokens` 256 + chunked prefill |
| prefix cache | on | on (radix) | block reuse on |
| levels × seeds | 320, 615 × 3 | 260, 560 × 3 | 260, 320 × seed 1 |

Seed 1 at U 260 / 320 is the same request stream as seed 1 of #12a / #12b (`levels/rep1_U=*`): pairwise
comparison per level, but n = 1 (noise ~± 0.02–0.05 standard attainment, note 15).

## 4. How to run (when the owner says)

1. Gate — setup check, before any GPU plan:
   - Lightning: on the CPU Studio `ENGINE=trtllm SLIM=1 bash scripts/vendors/lightning/setup_studio.sh`
     (no `trtllm install FAILED`); the `record` step is then the GPU-side check.
   - Modal: `python scripts/vendors/modal/cli.py check --engine trtllm` (first call pulls the NGC image).
     Must print `trtllm import ok`, all `trtllm flag --… ok`, `bench venv ok`.
2. `make ci` + `make dry PLAN=trtllm-l4-screen SESSION_NO=19a` (the dry run passed on the laptop, 2026-10-13).
3. Run: `make session VENDOR=lightning PLAN=trtllm-l4-screen SESSION_NO=19a`, or
   `python scripts/vendors/modal/cli.py session --plan trtllm-l4-screen --session 19a --image trtllm --hours 1.5`.

Cost estimate (UNVERIFIED — TRT-LLM's cold start on an L4 was never measured): ~1.0–1.2 h GPU →
Lightning ~0.8–0.95 credits (0.79/h), Modal ~$1.0–1.3. Cap 1.5 h.

## 5. Risks

1. **FP8 block checkpoint on sm89** (§1): may not start / may be slow → bf16 fallback = not the same weights as
   the baselines (the comparison then says "TRT-LLM bf16 vs vLLM FP8"; still useful, labelled).
2. Lightning pip install: CUDA 13.1 runtime + torch 2.10.0 vs the Studio's driver (580, CUDA 13.0); OpenMPI via
   sudo apt on the Studio (persistence of apt packages across machine switches UNVERIFIED); possible JIT needing
   `nvcc` 13.1.
3. Modal: NGC image ~20–30 GB first pull (minutes, billed CPU time); python path `/usr/bin/python3` UNVERIFIED;
   Modal client install into the NGC python UNVERIFIED; MPI under gVisor UNVERIFIED.
4. Client compatibility: `cached_tokens` may always read 0 (prefix-hit column meaningless); the smoke step checks
   `out_tokens == 256` (ignore_eos / min_tokens).
5. KV pool size differs from vLLM's (free-memory fraction): read the pool size in the server log before
   comparing; CUDA graph capture to batch 256 may lengthen the cold start (smoke `ready_s` shows it).
6. TRT-LLM usage telemetry (serve.py has a `TelemetryGroup`): opt-out env var not checked (UNVERIFIED).
7. Version is an rc; a newer rc may change flags (record step greps `--help` and fails in seconds).

## 6. Decision gate

Continue (capacity search + 3 seeds, maybe a ModelOpt per-tensor FP8 checkpoint) **only if**, at the same U:

- standard attainment ≥ **+10 %** over vLLM's seed 1 (relative, e.g. 0.82 → ≥ 0.90), **or**
- the same standard attainment at ≥ **+10 %** users (would need the capacity search to show; the screen gives a hint
  when U 320 clearly passes where vLLM is at its edge).

Otherwise stop: write the result (including "did not start" / "bf16 only"), no more GPU time on TRT-LLM.

## 7. First Modal attempt (19a, 2026-10-13) and the MPI fix

- 19a failed in FP8 and bf16: `MPI_ERR_OTHER` at `MPI_Isend` when TRT-LLM spawns MPI workers. First log line: `UCX ERROR scandir(/sys/class/net)` (gVisor has no `/sys/class/net`).
- Probe (`modal run scripts/vendors/modal/app.py::probe`, a few cents): `OMPI_MCA_pml=ob1` + `OMPI_MCA_btl=self,vader,tcp` spawns fine. `btl=self,vader` alone fails; `UCX_TLS=lo` fails.
- `TRTLLM_ENV` now sets both. Smoke (qwen3-4b-fp8, 1 stream): ready 221 s, TTFT 0.12 s, TPOT 80 ms (vLLM ~23 ms; unexplained, warm-up or settings). The driver concern (image 615.65 vs Modal 610.57) did not show.
- Next: rerun 19a, then apply the gate in section 6.

## 8. Screen result (19b, 2026-10-14) and the stop decision

```
 1 x L4, Modal, TRT-LLM FP8 (qwen3-4b-fp8), 1 seed     U=260    U=320
   strict                                              0.373    0.317
   standard                                            0.667    0.672
   relaxed                                             0.929    0.907
   n / failed / client lag p99                         523 / 0 / 5 ms   615 / 0 / 9 ms
 vLLM 1 x L4 (note 16): standard at U=320 0.861;  note 15 3 seeds at U=260: 0.886 +- 0.021
```

- Run: `results/runs/20261014-0200_session19b_trtllm-l4-screen` (MPI fix of section 7 in place). Smoke 249 s ok (TPOT 80 ms single stream, vLLM ~23 ms); validate 1425 s; cost ~$1.5 (estimate).
- Gate of section 6 is NOT met: standard is far below 0.90 and below vLLM at the same U (0.667 / 0.672 vs 0.861 at U=320); U=320 does not pass. Only relaxed holds (single run, no sd).
- Decision: STOP TRT-LLM on L4. No capacity search, no ModelOpt per-tensor FP8 checkpoint, no more GPU time.
- Reading (inferred, not tested): the 80 ms TPOT seen in the smoke is about 3.5x vLLM's; it matches the low attainment. Cause not found (settings, FP8 kernel on sm89, or build defaults).
- Limits: 1 seed, 2 levels, one engine config (no tuning), FP8 checkpoint only; "TRT-LLM is slower here" is for this setup, not a general claim.

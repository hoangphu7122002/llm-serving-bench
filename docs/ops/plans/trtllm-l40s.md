# Plans `trtllm-l40s` (30a) and `trtllm-l40s-host` (30b) — TensorRT-LLM against SGLang and vLLM on ONE L40S

`configs/plans/trtllm-l40s.yaml` · `configs/plans/trtllm-l40s-host.yaml` · experiments `configs/experiments/trtllm-l40s.yaml`, `trtllm-l40s-host.yaml` ·
prepared 2026-10-23, **not run** (CPU checks only). Modal, 1 x L40S, the TensorRT-LLM NGC image (`--image trtllm`, note 22).
Rules: [runbook-gpu-session.md](../runbook-gpu-session.md) (cost, ask first, log) · [runbook-gpu-session-modal.md](../runbook-gpu-session-modal.md) (commands, preemption).
Background: [note 22](../../notes/22-trtllm.md) (TRT-LLM on L4: lost, TPOT 80 ms single stream) · [note 14](../../notes/14-capacity-search-l40s-partial.md) (L40S edges) ·
[note 41](../../notes/41-kv-frameworks.md) section 3.3 (block reuse, `host_cache_size`).

```
 same trace (#4's config, seed 0), same SLOs (configs/slo.yaml), same 10-min windows, 30 s warm-up, stationary start, one engine start per plan
 ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
 30a  trtllm-serve (PyTorch backend) FP8 weights + FP8 KV, block reuse ON, max_num_tokens 256, chunked prefill     U = 1350, 1518, 1687
      record → smoke (FP8, else bf16; single-stream TPOT > 50 ms = the standard limit → validation skipped) → validate → report → push
 30b  = 30a + kv_cache_config.host_cache_size 64 GiB (pinned host tier), container RAM 96 GiB                   U = 1518, 1687
      record → validate → report → push          ONLY after 30a passed its gates
 baselines (NOT measured again): SGLang chunk 256 (9a / 10a) and vLLM triton 256 (9b / 10b), same L40S, same seed-0 stream
```

## 1. Question and what "better" means

Does NVIDIA's own engine serve more users at the standard SLO than SGLang and vLLM on the GPU with the best users per dollar (note 14:
L40S ~1.8-1.9x the users per $/h of an L4)? On one L4 it did not (19b: standard 0.667 / 0.672 at U 260 / 320, vLLM 0.861; note 22 section 8).
The L40S is the same architecture (Ada, sm89), so the L4 result is the prior: expect TRT-LLM to lose unless the 80 ms TPOT was an L4 artefact.

Reading rule (1 seed, noise about +-0.02-0.05 attainment near the edge, note 15):
- **TRT-LLM better**: standard >= the better of SGLang / vLLM **+ 0.05** at U 1518 or 1687 (the levels where the baselines are below 0.96),
  and not worse than -0.05 at 1350. Then 3 seeds and a capacity search would be the next plan (not prepared).
- **TRT-LLM worse**: standard <= the worse baseline - 0.05 at two of the three levels, or the smoke gate fired. Write the result and stop TRT-LLM.
- else **same within noise**.
- **Host tier pays** (30b vs 30a): standard +0.05 or more at 1518 or 1687 AND `server.log` shows the host pool allocated (else it is not a test).

## 2. Reused baselines (do not re-measure; source `docs/reports/results-slo-table.md`, runs in `results/runs/`)

| U | SGLang chunk 256: strict / std / relaxed (n) | run | vLLM triton 256: strict / std / relaxed (n) | run |
|---|---|---|---|---|
| 450 | 0.988 / 1.000 / 1.000 (722) | 9a | 0.983 / 1.000 / 1.000 (721) | 9b |
| 900 | 0.956 / 0.999 / 1.000 (1500) | 9a | 0.945 / 0.998 / 1.000 (1499) | 9b |
| **1350** | 0.886 / **0.982** / 1.000 (2204) | 9a | 0.881 / **0.985** / 1.000 (2203) | 9b |
| 1434 | 0.696 / 0.914 / 0.990 (2371) | 10a | - | - |
| **1518** | 0.617 / **0.849** / 0.964 (2574) | 10a | 0.801 / **0.959** / 0.998 (2579) | 10b |
| 1602 | - | - | 0.773 / 0.934 / 0.991 (2659) | 10b |
| **1687** | 0.473 / **0.733** / 0.918 (2818) | 10a | 0.649 / **0.883** / 0.982 (2823) | 10b |
| 2025 | 0.000 / 0.000 / 0.000 (3148) | 10a | 0.428 / 0.667 / 0.896 (3428) | 10b |
| 2700 | invalid (client stall) | 10a | invalid (client stall) | 10b |

Runs: `results/runs/20261011-1815_session9a_validate-u-chunk256`, `..._session9b_validate-u-vllm`, `20261011-2156_session10a_capacity-l40s-sglang`,
`..._session10b_capacity-l40s-vllm` (light files in git, heavy on HF). All are base levels `levels/U=<n>` = seed 0, the stream 30a / 30b replay.
Known difference: 9a / 9b ran 450 -> 900 -> 1350 on one engine start and 10a / 10b ran 2700 -> 2025 -> 1687 -> down; 30a runs 1350 -> 1518 -> 1687.
What the previous level left in the prefix cache belongs to other users' sessions, so the order should matter little; it is not zero.

## 3. What is new in the harness (everything else is reused: note 22's trtllm engine kind, smoke step, Modal NGC image)

- `SMOKE_MAX_TPOT_S` (smoke.sh, `plan_steps.py smoke --max-tpot-s`): single-stream TPOT above it writes `smoke.json` `ok: false` + `gate`, and the
  validate step skips itself. 0.05 s = the standard tier's TPOT limit: under load TPOT only grows, so the standard tier could not pass.
- 30b passes `llm_api_options.kv_cache_config.host_cache_size` (bytes) through `VALIDATE_ENGINE_ARGS`; `measure/adapters/engine.py` deep-merges it
  into the `--extra_llm_api_options` YAML (`validate/server.trtllm-options.yaml` shows it). Plan key `memory_gb: 96` sets the container RAM.
- Nothing in the record step can check `host_cache_size` (a YAML key, not a flag): an unknown key stops the engine at start (pydantic validation:
  UNVERIFIED that trtllm-serve's YAML is strict), so the first minutes of 30b tell.

## 4. Cost (Modal, per second: L40S 1.95/h = 0.000541667 · CPU core 0.0000131 · RAM 0.00000222 per GiB)

Rate 30a: 0.000541667 + 4 x 0.0000131 + 16 x 0.00000222 = 0.00062959 USD/s = **2.27 USD/h**. 30b: + 80 GiB more RAM = 0.00080719 USD/s = **2.91 USD/h**.

| plan | container | timeline (estimate) | GPU | CPU | RAM | **expected** | hard cap |
|---|---|---|---|---|---|---|---|
| 30a | 4 CPU, 16 GiB | record 2 + smoke 5 + start 4 + 3 x 11.5 + report 3 = ~50 min | 1.63 | 0.16 | 0.11 | **1.89** | 1.1 h = 2.49 |
| 30b | 4 CPU, 96 GiB | record 2 + start 5 + 2 x 11.5 + report 3 = ~33 min | 1.07 | 0.10 | 0.42 | **1.60** | 0.8 h = 2.32 |
| both | | ~83 min | 2.70 | 0.26 | 0.53 | **3.49** | 4.82 |

- 30a alone (the gate stops 30b) = ~1.9 USD. Early stop after U 1350 (section 6) = ~1.0 USD.
- Not counted: the NGC image pull (~20-30 GB, CPU build time, once per Modal account; 19b built it on one account only), the pre-paid check (~2 min of
  L40S, ~0.1 USD), storage. Level = 30 s warm-up + 600 s window + ~60 s tail; TRT-LLM cold start on L40S UNVERIFIED (L4: 221-249 s).
- `cli.py` asks the account chooser for GPU + RAM above 16 GiB only: 30a 1.95, 30b 2.07 USD (CPU is not in its estimate).

## 5. Before paying (stop at the first failure; fix on CPU)

1. Laptop, free: `make lint` · `make test` · `make dry PLAN=trtllm-l40s SESSION_NO=30a` · `make dry PLAN=trtllm-l40s-host SESSION_NO=30b` (the PR did these).
   `grep -A4 engine_args results/runs/dry-*_session30b_*/configs/validation.yaml` shows `host_cache_size: 68719476736`.
2. Credit: Modal usage page >= 5 USD left on the account that will run (`python scripts/vendors/modal/accounts.py status`); `cli.py status` shows nothing running.
3. **Image + versions + flags on an L40S** (~2 min, ~0.1 USD; first call on an account pulls the NGC image):
   `python scripts/vendors/modal/cli.py check --engine trtllm --gpu L40S` — expect `NVIDIA L40S`, `tensorrt_llm 1.3.0rc29`, `trtllm import ok`,
   every `trtllm flag --… ok`, `bench venv ok`, `/models` lists `qwen3-4b-instruct-2507-fp8` and `qwen3-4b-instruct-2507`. Any MISSING = stop.
4. Ask the owner: estimate above, run > 20 min (AGENTS.md cost rule). 30b is a second, separate approval after 30a's result.

## 6. Run, then the stop rules

```bash
ID=$(date +%Y%m%d-%H%M)
python scripts/vendors/modal/cli.py session --plan trtllm-l40s --session 30a --id $ID --gpu L40S --image trtllm --hours 1.1
# only after 30a passed (smoke ok, U 1350 standard >= 0.80); if 30a's smoke fell back to bf16 add --env VALIDATE_MODEL=qwen3-4b
python scripts/vendors/modal/cli.py session --plan trtllm-l40s-host --session 30b --id $ID --gpu L40S --image trtllm --hours 0.8
python scripts/vendors/modal/cli.py status        # `stop` ends everything
```

First 10 minutes of 30a (Modal log / `session.log`): `record ok`; `smoke.json` `ok: true`, `model: qwen3-4b-fp8`, `tpot_s` (vLLM single stream on L4 was ~0.023 s;
the L40S should be lower); `validate/engine_cmd.txt` has `--max_num_tokens 256`; `server.log` names the KV pool size (compare with SGLang's 521,720 tokens).
30b: `validate/server.trtllm-options.yaml` has `host_cache_size: 68719476736`; `server.log` mentions the secondary / host pool (grep -i "host\|secondary").

Stop rules (any one = `python scripts/vendors/modal/cli.py stop` now, then diagnose; never re-run the same id blindly):
- **Smoke gate fired** (automatic): `smoke.json` `gate` = single-stream TPOT > 50 ms. The validate step skips itself; the run ends with report / push (~12 min, ~0.45 USD).
  Do NOT run 30b. Record "TRT-LLM on L40S: TPOT x ms single stream" in note 22.
- **U 1350 standard < 0.80** after its level (~20 min in; both baselines are 0.98 there): owner's call to stop. 1518 / 1687 can only be lower.
- **Crash loop**: the engine dies or the container restarts more than once (`RESUMED after preemption` twice, `steps.txt` `validate failed` at start).
- **Hard cap**: `--hours 1.1` / `0.8` is the container timeout; never raise it on the day. The deadline guard ends non-final steps 10 min before it.
- **30b host pool missing**: `server.log` shows no host / secondary pool, or the engine fails at start on `host_cache_size`: stop, it measures nothing new.
- **No orphan**: at the end `status` shows no app; the run is on the Volume / HF (`HF.txt`); log it in [compute-log.md](../compute-log.md) (GPU minutes, USD).

## 7. Read the result (CPU)

```bash
make runs-pull SESSION=runs/${ID}_session30a_trtllm-l40s ARGS="--include 'validate/levels/*.json' 'report/*' '*.json' '*.txt'"
python scripts/analysis/slo_table.py      # regenerates docs/reports/results-slo-table.md: 30a / 30b rows next to 9a / 9b / 10a / 10b
```

Per U, put TRT-LLM next to the two rows of section 2 and apply the rule of section 1. Also read: `smoke.json` `tpot_s` (decode speed alone),
`total_tps` and `client_lag_p99_ms` per level (above 50 ms the client adds delay), `prefix_hit` (may read 0: whether trtllm fills `cached_tokens`
is UNVERIFIED, note 22), the KV pool size in `server.log` (a smaller pool than vLLM's is a config difference, not an engine property).

## 8. What this run cannot show

- One seed per level: a +-0.05 difference is noise. A "better" result needs 3 seeds before it is a claim.
- No tuning of TRT-LLM (budget 256 copied from vLLM; free_gpu_memory_fraction 0.85 of FREE memory; default scheduler): "TRT-LLM loses" means "with this
  config", as in note 22.
- FP8 weights are the block-scaled HF checkpoint; a ModelOpt per-tensor FP8 checkpoint (the documented sm89 path) is not tried.
- The host tier gets only what the GPU pool evicts; the L40S pool is ~3.5x the L4's, so the 64 GiB host tier is ~1.7x the GPU pool (note 20: the tier
  pays when it is several times the GPU pool). A null 30b result says "not at this ratio", not "host offload never helps".

# Plan `dynamo-a100` (31a) — NVIDIA Dynamo on 2 x A100-80GB: prefill / decode split and KV-aware routing against aggregated

`configs/plans/dynamo-a100.yaml` · experiment `configs/experiments/dynamo-a100.yaml` (variant agg-kv; the other two differ only in `layout` / `router`) ·
engine preset `configs/engines/dynamo-vllm.yaml` · steps `topo · record · dynamo-matrix · dynamo-report · report · push` · prepared 2026-10-23, **not run**
(CPU checks, a fake-engine dry run and a launcher test with a stub python only). Modal, `A100-80GB:2` in ONE container, image `dynamo` (`--image dynamo`).
Rules: [runbook-gpu-session.md](../runbook-gpu-session.md) · [runbook-gpu-session-modal.md](../runbook-gpu-session-modal.md).
Background: [note 18](../../notes/18-pd-debug.md) section 7.2 (2 x L4 PD failed on the prefill queue) · [note 19](../../notes/19-pd-vllm.md) section 10
(NIXL did not start under Modal's gVisor on L4) · [note 41](../../notes/41-kv-frameworks.md) section 3.4 (Dynamo, KVBM, NIXL, router).
Legend: **UNVERIFIED** = not confirmed in a primary source for the version used (Dynamo 1.6.0, released 2026-10-22).

```
 one container, 2 x A100-80GB (NVLink REQUIRED: the topo step stops the run without it), Qwen3-4B bf16, vLLM 0.31.0 workers under Dynamo 1.6.0
 same trace (#4's config, seed 0), same SLOs (configs/slo.yaml), levels U 1500 / 2250 / 3000, 30 s warm-up + 5-min window each
 ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
 variant   GPU0                         GPU1                          frontend router     what it isolates
 agg-kv    worker (prefill + decode)    worker (prefill + decode)     kv                  Dynamo's default for 2 workers
 disagg    DECODE worker (kv_consumer)  PREFILL worker (kv_producer)  kv (no choice)      the split, KV GPU1 -> GPU0 by NIXL
 agg-rr    worker                       worker                        round-robin         KV-aware routing (agg-kv vs agg-rr)
 per level, separately: queue wait per worker · prefill time · NIXL transfer time + GB/s · prefix hit · frontend TTFT  (scrape of /metrics every 5 s)
```

## 1. Questions

1. Does a 1 prefill + 1 decode split serve more users at the standard SLO than two aggregated workers on the same two GPUs (NVLink)?
   On 2 x L4 (SGLang + Mooncake, PCIe) it collapsed: standard 0.569 / 0.243 / 0 at U 400 / 520 / 800 against 0.895-0.951 for replicas. The KV copy took
   ~0.03 s; the cause was ONE prefill GPU serving all prompts (prefill_s p50 85-315 s at U >= 800) plus lost prefix reuse (note 18 section 7.2).
   NVLink and an A100 do not change that arithmetic, so the **prediction is: disagg loses at the high levels for the same reason**. The plan measures
   queue wait and transfer time separately so the reason is read, not guessed.
2. Does Dynamo's KV-aware router raise the prefix-cache hit and the attainment over round-robin on two aggregated workers? Vendor claim: 3x TTFT, 2x
   average latency vs random routing (R1-Distill-Llama-70B, 2 H100 nodes, 8 workers, 4K/800 tokens; note 41). Our workload has ~11-15 % prefix reuse
   (multi-turn sessions, note 14 / 18) and only 2 workers: expect a small gain.

## 2. Variants, and why "disagg with / without KV routing" is one measurement

- The KV router picks a worker by `(prefill blocks - cached-block credits) x prefill_load_scale + decode blocks` over the candidates (v1.2.0 router
  design, note 41). In the disagg layout there is ONE prefill worker and ONE decode worker: every request goes to the same pair whatever the router
  mode, so kv and round-robin make identical choices. Running both would buy noise, not information (~25 min, ~2.3 USD). The disagg variant runs with
  `--router-mode kv` (the v1.6.0 example's mode); the routing question is answered on the aggregated pair (agg-kv vs agg-rr), where the router has a choice.
- To compare routing under disaggregation needs >= 2 prefill or >= 2 decode workers (4 GPUs, v1.6.0 `disagg_router.sh`): not in this plan.
- Order = priority: agg-kv (reference), disagg (question 1), agg-rr (question 2). The cap cuts agg-rr first.

## 3. What the docs say a single node needs (read 2026-10-23; launch flags from the v1.6.0 example scripts)

| item | finding | status / source |
|---|---|---|
| launch, agg | `python -m dynamo.frontend --router-mode kv` + per GPU `CUDA_VISIBLE_DEVICES=i DYN_SYSTEM_PORT=… python -m dynamo.vllm --model … --block-size 64 --kv-events-config '{"publisher":"zmq",…}'` | `examples/backends/vllm/launch/agg_router.sh` at tag v1.6.0 |
| launch, disagg | decode `--disaggregation-mode decode --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}'`; prefill `--disaggregation-mode prefill … "kv_producer"` + KV events; the frontend sees a prefill worker and routes prefill first | `examples/backends/vllm/launch/disagg.sh` at v1.6.0 |
| examples' `--enforce-eager` | dropped here (CUDA graphs matter for decode TPOT; our vLLM configs never use eager) | our choice |
| etcd / NATS | v1.6.0 frontend defaults: discovery `etcd`, request plane `tcp`, event plane `zmq`; `--discovery-backend file` exists (`DYN_FILE_KV`). The vLLM backend overview still says the launch scripts expect etcd + NATS ("requests hang" without them). We run file discovery + tcp + zmq, **no etcd, no NATS** | `components/src/dynamo/frontend/frontend_args.py` v1.6.0; whether the workers need nothing else is **UNVERIFIED** (first start shows it: stop rule 3) |
| RDMA | The K8s guide: "Dynamo needs RDMA for disaggregated serving" (~98 s TTFT over TCP vs 200-500 ms with RDMA, setup not given) — written for pods, where NVLink between pods is blocked and same-node pods use the NIC. The v1.6.0 design page: "NIXL handles the direct GPU-to-GPU transfer using the optimal available transport (NVLink, InfiniBand/UCX, etc.)". **Here both workers are in ONE container on one node: no RDMA NIC is needed if UCX uses CUDA IPC over NVLink** | docs.dynamo.nvidia.com K8s disaggregation-communication (dev) · `disaggregated-serving.md` v1.6.0; that UCX picks cuda_ipc / NVLink in this container is **UNVERIFIED** (the link probe measures it) |
| NVLink | no Dynamo page requires it on one node; this plan requires it because the owner's question is the NVLink case (PCIe was the L4 case) | owner's decision |
| KVBM (KV offload) | not used here (no offload in the question); in the v1.2.0 docs KVBM supports vLLM and TensorRT-LLM, **not SGLang**: one reason the vLLM backend is used | `docs.nvidia.com/dynamo/v1.2.0/components/kvbm.md` |
| transfer metadata | vLLM: `kv_transfer_params`, the decode side waits for the prefill (SGLang: decode may start during the transfer) | v1.2.0 disaggregated-serving design page |
| versions | ai-dynamo 1.6.0 `vllm` extra pins vllm 0.31.0 + nixl[cu13] 1.4.1 | `pyproject.toml` at v1.6.0; the NGC `vllm-runtime:1.6.0` tag is UNVERIFIED (not used: pip venv instead) |
| metrics | frontend `:port/metrics` (`dynamo_frontend_time_to_first_token_seconds`, `_inter_token_latency_seconds`, `_queued_requests`, …); workers only with `DYN_SYSTEM_PORT` set (vLLM `vllm:*` series pass through) | v1.6.0 metrics catalog + vLLM observability page; `vllm:nixl_*` names under Dynamo **UNVERIFIED** (they are vLLM 0.30.0's) |

## 4. What is new in the harness

```
 cli.run (load generator, unchanged)  ──HTTP──▶  {port} dynamo.frontend  ──tcp──▶  dynamo.vllm GPU0  /  dynamo.vllm GPU1
                                                      ▲ engine = scripts/vendors/dynamo/launch.sh (one process group; any child exits → all stop)
 scrape.py: /metrics of frontend, GPU0, GPU1 every 5 s → validate-<variant>/dynamo-metrics.jsonl
 levels/U=<n>.json now carries window_epoch [start, end] (epoch s) → dynamo_compare.py cuts the metrics by it
```

- Engine kind `dynamo` (`measure/adapters/engine.py`): the preset's `command` formatted with `{python} {port} {model_path}` + flags; preset key
  `ready_chat: true` = ready only when a 1-token chat is answered (the frontend answers `/health` before the workers register).
- `scripts/vendors/dynamo/launch.sh` (ports from the frontend port P: workers P+1 / P+2, KV events P+11 / P+12, NIXL side channel P+21 / P+22),
  `scrape.py` (stdlib), `link_probe.py` (torch copy GB/s both ways, peer access, one NIXL / UCX WRITE GPU1 -> GPU0).
- Steps: `topo` (NVLink gate: `nvidia-smi topo -m` NV<n>, else `nvidia-smi nvlink -s` active links, else copy >= 80 GB/s both ways; unknown = no;
  writes `topo.json`; validate and dynamo-matrix skip themselves without it), `dynamo-matrix` (validate once per variant, `VALIDATE_DIR=validate-<name>`),
  `dynamo-report` (`scripts/analysis/dynamo_compare.py` → `report/dynamo-compare.md`). `record` checks the launcher's flags in both `--help` outputs.
- Modal: image `dynamo` = CUDA 13.0.1 base + pip venv `/opt/dynamo` (`ai-dynamo[vllm]==1.6.0`) + bench venv, defined only with `BENCH_DYNAMO=1`
  (`cli.py --image dynamo` / `check --engine dynamo`); the main image and every other plan are untouched. vLLM compile cache: `/cache/vllm-dynamo`.
- Tests: unit (plan, gates, matrix, compare, Modal gating) and `tests/integration/measure/test_dynamo_launcher.py` (launcher + Engine with a stub python:
  commands per layout, chat readiness, scraper file, the whole group stops, a dying worker stops the launcher).

## 5. Levels and load (no A100 measurement exists)

- One L40S (FP8 weights + FP8 KV) holds standard to ~1450-1650 users (note 14). One A100-80GB in bf16: ~2.3x the memory bandwidth for 2x the weight bytes
  (decode step about the same), similar dense bf16 compute: **assumed** about one L40S per GPU, so two aggregated GPUs ~3000 users.
- U 1500 = half that, 2250 = 3/4, 3000 = at the aggregated edge. At 3000 the single prefill GPU of the disagg layout must do ALL prompt work
  (~5 new prompt tokens / s per user on this trace: ~15k tok/s); the prefill worker gets a 2048-token budget (no decode to protect) to give it its best chance.
- 5-min windows (not 10): this is a screen between variants on the same stream, and the L4 PD failure was a collapse, not a 0.02 effect. 1 seed.
- Load generator in 3 processes (`VALIDATE_WORKERS`): one process stalled at U 2700 on the L40S (note 14). Client lag p99 > 50 ms = a lower bound.

## 6. Cost (Modal, per second: A100-80GB 2.50/h each = 0.000694444 · CPU core 0.0000131 · RAM 0.00000222 per GiB)

Rate: 2 x 0.000694444 + 8 x 0.0000131 + 32 x 0.00000222 = 0.00156473 USD/s = **5.63 USD/h** (8 cores and 32 GiB = the default 4 cores + 16 GiB per GPU).

| part | minutes (estimate) | USD |
|---|---|---|
| container start + topo + record | 1 + 1.5 + 1.5 = 4 | 0.38 |
| agg-kv: cold start of 2 workers (vLLM 0.31.0 compile, UNVERIFIED) + 3 levels x (0.5 + 5 + ~0.5) | 8 + 18 = 26 | 2.44 |
| disagg: start (compile cache warm) + 3 levels | 5 + 18 = 23 | 2.16 |
| agg-rr: start + 3 levels | 5 + 18 = 23 | 2.16 |
| dynamo-report + report + push | 3 | 0.28 |
| **expected total** | **~79 min (77-83)** | **~7.4 (7.2-7.8)**: GPU 6.6 · CPU 0.5 · RAM 0.3 |
| hard cap `--hours 1.5` | 90 | **8.45** |
| pre-paid `check --engine dynamo` (section 7, step 3) | ~3 | ~0.3 |

- Within the 6-8 USD target when the starts are as estimated; slower starts cut agg-rr's last levels (the deadline guard ends the matrix 7 min before the cap,
  then the reports and the push still run). The account chooser counts GPUs only: 7.50 USD for 1.5 h; keep >= 9.5 USD on that account.
- Not counted: the image build (pip install of ai-dynamo[vllm] + vLLM, CPU time, once per account), storage. The models are on the Volume (qwen3-4b bf16 used before).

## 7. Before paying (stop at the first failure; fix on CPU)

1. Laptop, free: `make lint` · `make test` · `make dry PLAN=dynamo-a100 SESSION_NO=31a` (fake engine for every variant; produces `report/dynamo-compare.md`)
   · `uv run pytest tests/integration/measure/test_dynamo_launcher.py` (the PR did these; repeat after any edit).
2. Credit: >= 9.5 USD left on the account that will run (`python scripts/vendors/modal/accounts.py status`); `cli.py status` shows nothing running.
3. **NVLink + NIXL + image + flags, before the plan** (~3 min of 2 x A100, ~0.3 USD; the first call builds the image):
   `python scripts/vendors/modal/cli.py check --engine dynamo --gpu A100-80GB:2` — read, in order:
   - `nvidia-smi topo -m`: `NV<n>` between GPU0 and GPU1 (A100 SXM: NV12). Under gVisor the matrix may fail ("Failed to run topology matrix", note 19):
     then `nvidia-smi nvlink -s` and the probe's `p2p_gbps` decide.
   - `NVLINK VERDICT {"ok": true, "nvlink": true, …}`. **ok false or nvlink null = STOP**: no NVLink, the plan would measure nothing (the topo step would
     stop it anyway after ~5 min, ~0.5 USD). Ask the owner (another GPU type, or a PCIe run = the L4 question again).
   - `LINK {… "nixl": {"ok": true, "gbps": …}}`. **nixl ok false** (e.g. `scandir(/sys/class/net)`, `NIXL_ERR_BACKEND`) = the disagg variant will die at start
     (the agg variants do not move KV between GPUs). Ask the owner: run with `--env 'DYNAMO_VARIANTS=[{"name": "agg-kv", "args": {"layout": "agg", "router": "kv"}}, {"name": "agg-rr", "args": {"layout": "agg", "router": "round-robin"}}]'`
     (routing question only, ~55 min, ~5.2 USD) or not at all. Untested UCX workarounds are in note 19 section 10.2.
   - `ai-dynamo 1.6.0 vllm 0.31.0 nixl 1.4.1 torch …`, `dynamo import ok`, every `frontend flag --… ok` and `worker flag --… ok`; `/models` lists
     `qwen3-4b-instruct-2507`. Any MISSING or `dynamo install FAILED` in the build log = stop (fix the image on CPU).
4. Ask the owner: estimate above, run > 20 min (AGENTS.md cost rule), and the variant list (all three, or agg-only after step 3).

## 8. Run

```bash
ID=$(date +%Y%m%d-%H%M)
python scripts/vendors/modal/cli.py session --plan dynamo-a100 --session 31a --id $ID --gpu A100-80GB:2 --image dynamo --hours 1.5
python scripts/vendors/modal/cli.py status        # `stop` ends everything
```

First 15 minutes (Modal log / `session.log`): `topo ok` and `topo.json` `"ok": true`; `record ok`; `variant agg-kv: {"layout": "agg", "router": "kv"}`;
in `validate-agg-kv/server.log` lines `[worker0]` / `[worker1]` loading the model, `[frontend]` up, then the first level starts (the engine is ready only
after a chat answered); `validate-agg-kv/dynamo-metrics.jsonl` grows with `"lines"` records for `frontend`, `gpu0`, `gpu1` (not only `"error"`).
Output lengths: our client fixes them with `ignore_eos` / `min_tokens`; whether the Dynamo frontend passes both to vLLM is **UNVERIFIED**. After the first
level, the level parquet's output token counts against the asked lengths show it. If not honoured, the three variants still share the same
frontend (the comparison between them holds) but the levels are not comparable with the L4 / L40S runs: write that next to the result.

## 9. Stop rules (any one = `python scripts/vendors/modal/cli.py stop` now, then diagnose; never re-run the same id blindly)

1. **No NVLink** (automatic): `topo` fails, validate / dynamo-matrix skip themselves, the run ends with the reports (~5 min). Nothing to stop by hand.
2. **A variant does not start** (automatic per variant): its engine error is in `validate-<name>/server.log`, the next variant runs. If **agg-kv** does not
   start, stop the app: the other variants use the same workers and frontend.
3. **Workers never register** (etcd / NATS needed after all): agg-kv not ready after 15 min (`[launch]` lines, no chat answered; cli.run's ready timeout
   is 900 s, so each variant would burn 15 min, ~1.4 USD): stop; the fix is etcd + NATS in the image (CPU work), not a rerun.
4. **Disagg collapse is expected, not a stop**: standard 0 at 2250 / 3000 for disagg is a result (question 1). Read the queue / transfer split.
5. **Client stall**: `client_lag_p99_ms` > 1000 at a level = the load generator is the bottleneck; the level is invalid (note 14 U 2700). Stop if it happens
   at 1500 (8 cores are not enough: needs a plan key for more CPU); at 3000 only mark the level.
6. **Crash loop**: the container restarts more than once (`RESUMED after preemption` twice) or the log ends with no traceback (killed for RAM).
7. **Hard cap**: `--hours 1.5` is the container timeout; never raise it on the day. The deadline guard ends the matrix 7 min before it.
8. **No orphan**: at the end `status` shows no app; the run is on the Volume / HF (`HF.txt`); log it in [compute-log.md](../compute-log.md).

## 10. Read the result (CPU)

```bash
make runs-pull SESSION=runs/${ID}_session31a_dynamo-a100 ARGS="--include 'validate-*/levels/*.json' 'validate-*/dynamo-metrics.jsonl' 'configs/*' 'report/*' '*.json' '*.txt'"
python scripts/analysis/dynamo_compare.py results/runs/${ID}_session31a_dynamo-a100     # = report/dynamo-compare.md
```

- **Question 1 (split)**: disagg pays if its standard attainment is >= agg-kv **+ 0.05** at a level (1 seed: +-0.02-0.05 is noise). If it loses, the
  second table says why: prefill-worker queue wait >> NIXL seconds per transfer = the single prefill queue (the L4 result again, on NVLink);
  NIXL seconds large or GB/s far below the probe's = the transport; decode-worker waiting high with an idle prefill worker = the decode pool.
- **Question 2 (routing)**: the KV router pays if agg-kv >= agg-rr + 0.05 at a level, or its per-worker prefix hit is clearly higher (+5 points) at the
  same attainment. Our own sticky prefix-hash routing gave no measurable gain on 4 x L4 (note 16, run 18i: standard 0.834 vs 0.838): a null result fits.
- Frontend TTFT mean vs the client's TTFT: a gap = time in the frontend / router / network, not in the engines.
- The rows also enter `docs/reports/results-slo-table.md` via `python scripts/analysis/slo_table.py` (one group per `validate-<variant>/`).

## 11. What this run cannot show

- One seed, 5-min windows, three levels: brackets and directions, not capacities. No A100 baseline outside Dynamo (plain vLLM replicas) was planned:
  agg-rr is the closest stand-in (Dynamo frontend overhead included).
- 1P + 1D is the smallest split; Dynamo's published gains come from 8+ GPUs and long prompts (R1 / 70B, 3-4K input). The planner, KVBM offload and 2P / 2D
  layouts are out of scope.
- bf16 weights and KV (the owner's choice for A100): not comparable to the FP8 L4 / L40S numbers except as context.
- Metric names under Dynamo 1.6.0 / vLLM 0.31.0 are UNVERIFIED: a missing series shows "-" and the split for that column must come from the server logs.

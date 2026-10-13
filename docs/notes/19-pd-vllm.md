# 19 — Prefill / decode disaggregation with vLLM 0.30.0 on 2 x L4 (debug matrix + capacity screen)

*2026-10-12 · **Status: matrix run as 17c (2026-10-13): NIXL does not start; DECISION: vLLM PD is not run any more (section 10).** Plans `pd-debug-vllm`
(17b, the debug matrix; the 17b attempt was skipped by the deadline, rerun as 17c) and `two-l4-pd-vllm` (17a, the capacity screen; never ran). The text below is the plan as written.
Code: `src/gateway/vllm_pd.py` (pure), `src/gateway/vllm_pd_proxy.py` (router flows), small hooks in `gateway/domain.py`,
`gateway/adapters.py`, `cli/route.py` (`--pd-protocol`), `measure/adapters/replicas.py` (per-replica env, kind check); the matrix:
`measure/{domain,adapters}/pd_vllm_matrix.py`, `cli/pd_vllm_matrix.py`, `scripts/steps/pd-vllm-matrix.sh`. Image: `nixl` (and, separate
commit, `mooncake-transfer-engine-cuda13==0.3.13.post1`) appended to `scripts/vendors/modal/vllm-requirements.txt` — **not built**. Every expected
result below is a HYPOTHESIS until measured.*

## 1. Question

SGLang PD with Mooncake TCP failed on Modal 2 x L4: KV transfer errors under load, then sticky `failed_sessions` (by design, sglang
[#13054](https://github.com/sgl-project/sglang/issues/13054); [#23272](https://github.com/sgl-project/sglang/issues/23272): L40S prefill and
decode on two machines, KV transfer failures at ~4 req/s sustained, "switching the PD transfer backend to NIXL resolves the issue"). Note 18 (branch `feat/pd-debug`) holds the SGLang debug matrix (plans `pd-debug` 16b, `pd-debug-nixl` 16c). Same question for vLLM 0.30.0 (our vLLM venv, FP8
weights + FP8 KV, `--linear-backend triton`, max-num-batched-tokens 256 = the 1xL4 vLLM config):

1. **Which KV transfer variant works at all** between the two L4 of one Modal container, and at how many GB/s? (17b, ~40 min, ~$1.5)
2. Only if one works well: **does vLLM PD serve more users at the SLO** than the 2xL4 layouts of note 16? (17a, ~1 h, ~$2.2)

```
 client ─► router (cli.route --policy pd --pd-protocol vllm)
              │ 1. POST prefill: stream false, max_tokens 1, kv_transfer_params {do_remote_decode: true}
              ▼
           GPU0 vLLM  kv_producer ── answer: kv_transfer_params {remote_engine_id, remote_block_ids, host, port}
              │                     KV cache  GPU0 ──(NIXL: push = GPU0 WRITEs / pull = GPU1 READs; UCX cuda_ipc | tcp | host)──► GPU1
              │ 2. POST decode: the ORIGINAL request + those kv_transfer_params
              ▼
           GPU1 vLLM  kv_consumer ── SSE stream ──► router ──► client (bytes passed through as they come)
```

## 2. Prior art (links; what holds after reading the v0.30.0 source)

| claim | source | status here |
|---|---|---|
| Same node, 2 GPUs over PCIe P2P, **no RDMA** (GCP g4, 2 x RTX PRO 6000): default `NixlConnector` (= `NixlPullConnector`, READ via UCX `cuda_ipc`) moved KV at **0.50 GB/s** (30k-token prompt, 2158 MB in 4.35 s); `NixlPushConnector` (WRITE) **49 GB/s** (0.044 s). Standalone NIXL: WRITE 370-414 Gbit/s, READ ~4 Gbit/s. Push is missing from the usage doc | vLLM [#52607](https://github.com/vllm-project/vllm/issues/52607) (open), docs PR [#52636](https://github.com/vllm-project/vllm/pull/52636) (open) | issue read; both connectors exist at v0.30.0 (§3). Their box had `can_device_access_peer = True`; ours is unknown. A comment suggests `UCX_CUDA_IPC_ENABLE_GET_ZCOPY=on` for pull (untested anywhere → variant `pull-get-zcopy`) |
| MooncakeConnector picks a wrong host IP on multi-homed hosts; set `VLLM_HOST_IP` | [#42023](https://github.com/vllm-project/vllm/issues/42023) (closed) | we always set `VLLM_HOST_IP=127.0.0.1` (one container) |
| Mooncake bootstrap / transfer failures can leave PD requests waiting with no terminal error | [#55870](https://github.com/vllm-project/vllm/issues/55870) (open) | the router 502s when the prefill side fails before decode's first byte; per-request client timeout 90 s in the matrix |
| Mooncake KV corruption under concurrent transfers (`batch_transfer_sync_write` race) | [#44238](https://github.com/vllm-project/vllm/issues/44238) (open) | not checked by the matrix (it checks errors, not answer quality) |
| Decode stuck in `WAITING_FOR_REMOTE_KVS`, then "Timeout waiting for P side ready" | [#50719](https://github.com/vllm-project/vllm/issues/50719) (closed) | would show as timeouts at c64 / rate4 |
| NIXL pull: one wedged connection strands decode KV blocks; an aborted READ keeps its blocks; UCX endpoints leak on re-handshake | [#59971](https://github.com/vllm-project/vllm/issues/59971), [#59872](https://github.com/vllm-project/vllm/issues/59872), [#59956](https://github.com/vllm-project/vllm/issues/59956) (open) | pull is a comparison variant only; push is the primary |
| PCIe P2P not used for KV on Intel Arc | [#53796](https://github.com/vllm-project/vllm/issues/53796) (open) | other hardware; reminds that "P2P exists" must be measured, not assumed |
| `P2pNcclConnector` request-id mismatch bugs | #34277, #42839 (closed) | **not registered in v0.30.0** (`kv_connector/factory.py` has no P2pNccl entry): not a variant |
| "Disaggregated prefill DOES NOT improve throughput" (it tunes TTFT / ITL tails); experimental | [disagg_prefill docs](https://docs.vllm.ai/en/latest/features/disagg_prefill/) (same text at the tag) | §8 |

## 3. vLLM 0.30.0 PD — verified from the source at tag `v0.30.0` (`ced6857`, read on GitHub, nothing installed)

| topic | fact | file |
|---|---|---|
| connectors | registered: `NixlConnector`, `NixlPullConnector`, `NixlPushConnector`, `MooncakeConnector`, `MooncakeStoreConnector`, `LMCacheConnectorV1`, `LMCacheMPConnector`, `OffloadingConnector`, `SimpleCPUOffloadConnector`, `MultiConnector`, `MoRIIOConnector`, `FlexKVConnectorV1`, `HF3FSKVConnector`, … — `NixlConnector` is a backward-compatible alias of `NixlPullConnector` | `distributed/kv_transfer/kv_connector/factory.py`, `v1/nixl/connector.py` |
| config | `--kv-transfer-config '<json>'`: `kv_connector`, `kv_role` ∈ `kv_producer` / `kv_consumer` / `kv_both` (kv_both deprecated for NIXL), `kv_load_failure_policy` ∈ `fail` (default) / `recompute`, `kv_buffer_device` (`cuda` default; `cpu` = NIXL host staging), `kv_connector_extra_config` | `config/kv_transfer.py`; `engine/arg_utils.py` (`--kv-transfer-config`, `--enforce-eager`) |
| NIXL extra config | `kv_lease_duration` (30 s; the decode side's heartbeats extend it while the request queues), `backends` (`["UCX"]`), `num_threads` (4), `engine_ttl` (3600), `enforce_handshake_compat` (true: P and D must match model / dtype / KV layout / backend), push: `push_registration_timeout` (= `decoder_kv_blocks_ttl`, 480 s) | `v1/nixl/base_scheduler.py`, `base_worker.py`, `push_scheduler.py` |
| env | `VLLM_NIXL_SIDE_CHANNEL_HOST` (localhost) / `_PORT` (5600; unique per engine on a host), `VLLM_MOONCAKE_BOOTSTRAP_PORT` (8998, prefill), `VLLM_HOST_IP` (Mooncake worker address via `get_ip()`), `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT` (480). vLLM sets `UCX_RCACHE_MAX_UNRELEASED=1024` itself | `envs.py`, `distributed/nixl_utils.py` |
| NIXL protocol | prefill request: same body with `stream: false`, `max_tokens: 1` (+ `max_completion_tokens: 1`), no `stream_options` / `min_tokens`, `kv_transfer_params = {do_remote_decode: true, do_remote_prefill: false, remote_*: null}`; its JSON answer carries `kv_transfer_params`; decode request = original body + those params, streamed. **Same for push and pull** (push: P keeps its blocks for the lease, D registers its blocks, P WRITEs into them) | `tests/v1/kv_connector/nixl_integration/toy_proxy_server.py`, `v1/nixl/push_scheduler.py` |
| Mooncake protocol | different: both sides at once with one `transfer_id`; decode also gets `remote_bootstrap_addr` (`http://<prefill host>:<bootstrap port>`) and `remote_engine_id` (`GET <bootstrap>/query` → `{"0": {"engine_id": …}}`); `mooncake_protocol` extra config, default **rdma** (we set tcp) | `examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py`, `v1/mooncake/mooncake_connector.py`, `mooncake_utils.py` |
| metrics | Prometheus `vllm:nixl_xfer_time_seconds`, `vllm:nixl_bytes_transferred` (histograms), `vllm:nixl_num_failed_transfers`, `vllm:nixl_num_failed_notifications`, `vllm:nixl_num_kv_expired_reqs` (counters); log line `KV Transfer metrics: … Throughput (MB/s)=…` | `v1/nixl/stats.py`, docs `nixl_connector_usage.md` |
| packages | `requirements/kv_connectors.txt`: `nixl == 1.4.1`, `mooncake-transfer-engine >= 0.3.12` (on CUDA 13 the Dockerfile swaps in `mooncake-transfer-engine-cuda13` of the same version), `lmcache`, `cupy-cuda13x`. PyPI: `nixl 1.4.1` is a meta wheel requiring `nixl-cu12==1.4.1` and `nixl-cu13==1.4.1` (cp312 manylinux x86_64 wheels exist); `mooncake-transfer-engine-cuda13 0.3.13.post1` (cp312 wheel) | `requirements/kv_connectors.txt`, `docker/Dockerfile`, pypi.org JSON |
| dtype / layout | the NIXL handshake rejects mismatched model / KV dtype / layout / backend (compat hash) → both roles get the same shared flags (FP8 KV, block size default); nothing in the connector refuses FP8 KV or FlashInfer | `v1/nixl/base_worker.py` |

**Not verified (only a run can tell):** that `nixl-cu13 1.4.1` imports and its bundled UCX finds `cuda_ipc` next to torch 2.13 / CUDA 13
on sm89; whether Modal's sandbox (gVisor, `nvidia-smi topo -m` already failed there with "Failed to run topology matrix") allows CUDA IPC
between two processes and PCIe P2P between the two L4; NixlPushConnector + FP8 KV + FlashInfer on sm89; KV GB/s on L4 (PCIe Gen4 x16
peak ~25 GB/s; host-staged lower); Mooncake TCP under vLLM; whether chunked prefill 256 on the prefill engine is a good choice (kept equal
to 16a for the comparison).

## 4. How PD could fail on 2 x L4 in Modal — ranked hypotheses, and the variant that tests each

| # | hypothesis | evidence that would confirm it |
|---|---|---|
| H1 | **No CUDA IPC across processes in the sandbox** → UCX has no `cuda_ipc`; NIXL falls back to `cuda_copy` + tcp / shm through host memory (slow) or fails to register / map memory (errors) | probe `cuda_ipc.ok: false`; `push` slow or failing while `push-no-ipc` / `push-host-buf` behave the same; `push-ipc-only` fails at start or smoke |
| H2 | **No PCIe P2P between the two L4** (`can_device_access_peer` false, topo PHB/SYS or unreadable) → IPC copies stage through host: works, ~5-12 GB/s instead of ~20+ | probe peer access false + GPU0→GPU1 copy GB/s ≈ host copy GB/s; KV GB/s of `push` ≈ that |
| H3 | **READ is slow (vllm#52607)** → pull ≈ 0.5 GB/s; long prompts (6000 tokens = 422 MiB) take ~1 s to move, leases expire under load | `pull` KV GB/s ≪ `push`; expired leases / timeouts at c64 / rate4 for pull only; `pull-get-zcopy` fixes it or not |
| H4 | UCX transport / address selection inside the container (no IB device, several interfaces) → handshake errors | errors in the first request of every NIXL variant ("no kv path"), log lines from `nixl` / `ucx` before it |
| H5 | **Lease expiry under queueing** (decode queue long at high load) → KV freed before D reads / P writes | `kv_expired_reqs > 0` at c64 / rate4; `push-lease120` passes where `push` fails |
| H6 | KV load failures are real but hidden by recompute | `push-recompute` "works" while `push` (fail) fails: then PD is degenerate (decode prefills itself) — not a PD result |
| H7 | Mooncake TCP problems as in SGLang (#44238 / #55870 / #50719) | `mooncake-tcp` fails while NIXL variants work → the SGLang failure was the transport, not PD |
| H8 | FP8 KV / FlashInfer layout incompatible with NIXL on sm89 | every NIXL variant "no kv path" with a compat-hash / layout error; Mooncake may still work |
| H9 | Prefill GPU saturates at ~4 req/s of 512-6000-token prompts (≈ 11k prompt tokens/s) | `rate4` fails by timeouts with `prefill_s` large in `requests.router.jsonl` but `decode_first_s` small — the queue, not the KV path |

## 5. The matrix (plan `pd-debug-vllm`, session 17b) — what each variant proves

One container, 2 x L4. First the GPU link probe (`pd-matrix/probe.json`): `nvidia-smi topo -m`, `topo -p2p r`, `topo -p2p w`, and in the
vLLM venv's torch: `can_device_access_peer(0,1)` / `(1,0)`, GPU0→GPU1 / GPU0→host / host→GPU1 copy GB/s (256 MiB × 5), and a CUDA IPC
test (a spawned process opens a cuda:0 tensor by IPC handle and copies it to cuda:1) — the mechanism NIXL's `cuda_ipc` needs.

Then per variant, in this order (the deadline drops the tail): start prefill (GPU0, kv_producer) + decode (GPU1, kv_consumer) + router
→ one smoke request → stages `seq` (3 requests one at a time; stops at the first failure) → `c4` (8 requests) → `c16` (32) → `c64` (64)
→ `rate4` (~4 req/s for 45 s, open loop). Prompts cycle 512 / 2048 / 6000 tokens (KV 36 / 144 / 422 MiB in FP8), unique per request (no
prefix-cache hits), 32 output tokens, streamed, 90 s client timeout. A stage below 50 % ok ends the variant.

| variant | overrides of the base (push, fail policy, `UCX_NET_DEVICES=all`) | proves |
|---|---|---|
| `push` | — (`NixlPushConnector`) | the primary candidate works on our hardware, and its KV GB/s |
| `pull` | `kv_connector: NixlConnector` | reproduces #52607 on L4 (READ vs WRITE GB/s); the default is a trap or not |
| `push-no-ipc` | `UCX_TLS=^cuda_ipc` | KV through host memory / TCP: the fallback speed; if it works and `push` does not → IPC/P2P is the problem (H1) |
| `push-ipc-only` | `UCX_TLS=cuda_ipc,cuda_copy,tcp` | CUDA IPC really works between the engines in the sandbox (H1) |
| `mooncake-tcp` | `kv_connector: MooncakeConnector`, `mooncake_protocol: tcp` | the SGLang 16a transport under vLLM's connector (H7); router flow `vllm-mooncake` |
| `push-host-buf` | `kv_buffer_device: cpu` | vLLM's own host staging: a path that needs no GPU-to-GPU mapping at all |
| `pull-get-zcopy` | pull + `UCX_CUDA_IPC_ENABLE_GET_ZCOPY=y` | the knob suggested in #52607's comments (unverified UCX variable) |
| `push-recompute` | `kv_load_failure_policy: recompute` | whether load failures are being hidden (H6) |
| `push-lease120` | `kv_extra.kv_lease_duration: 120` | lease expiry under load (H5) |

Engine flags: the vLLM 1xL4 config + `--enforce-eager` (no torch.compile / CUDA graphs) so each of ~9 starts takes ~1-2 min instead of
~3-4. It changes step times (TTFT numbers are only comparable between rows), not the KV path. 17a runs without it. Ports move by +10 per
variant (no clash with a listener that has not closed yet); each variant's process groups are killed, then `pkill` for leftovers, and the
GPUs must show < 1 GiB used before the next start.

## 6. How to read `pd-matrix/verdict.md`

| column | meaning |
|---|---|
| verdict | `works` (every stage 100 %) · `works (partial)` (the deadline cut stages) · `degrades` (fails under load) · `broken` (sequential fails) · `no kv path` (engines up, the smoke request through the router failed) · `no start` (an engine never became healthy) · `not run` (deadline) |
| ready_s | seconds until both engines and the router were healthy |
| seq … rate4 | ok / sent per stage; `skip` = not run because an earlier stage failed |
| TTFT p50 c16 | median time to first token at concurrency 16 (eager engines: compare rows, not with 17a) |
| KV GB/s | `vllm:nixl_bytes_transferred_sum / vllm:nixl_xfer_time_seconds_sum` over both engines (push: P records, pull: D records); `-` for Mooncake |
| expired | `vllm:nixl_num_kv_expired_reqs` |
| first error | the first request-level or engine error; `<variant>/result.json` has `log_errors` (first error line of each log + the 5 lines before it), `router` (prefill_s / decode_first_s medians, prefill answers without kv params), every stage's statuses |

Rules of thumb: KV GB/s ≥ ~10 → transfer is cheap (a 2k prompt ≈ 15 ms); ~1 → it adds ~0.15-0.4 s to TTFT of mid/long prompts; ≤ 0.5 →
PD cannot win. `decode_first_s` (router log) ≈ KV transfer + one decode step; `prefill_s` large with small `decode_first_s` = prefill queue
(H9), not KV.

## 7. Run commands, time, cost, gate

```
# GATE (owner's go; CPU image build is small, check ~$0.05): rebuild the image, then
python scripts/vendors/modal/cli.py check --gpu L4:2 --engine vllm        # must print "vllm nixl ok" and "vllm mooncake ok"
# 17b: the matrix, ~40 min, cap 0.85 h (~$1.9 at ~$2.2/h for L4:2, price unverified)
python scripts/vendors/modal/cli.py session --plan pd-debug-vllm --session 17b --gpu L4:2 --hours 0.85
# 17a: ONLY if 17b says push "works" with KV GB/s that makes sense; ~1 h, cap 1.6 h (~$3.5)
python scripts/vendors/modal/cli.py session --plan two-l4-pd-vllm --session 17a --gpu L4:2 --hours 1.6
```

Before a GPU session: `make ci` + `make dry PLAN=<plan> SESSION_NO=<N>` (both plans pass the dry run on the fake engine, which plays
vLLM's PD protocol: kv_transfer_params checks, a Mooncake bootstrap `/query`, NIXL Prometheus series).

## 8. What to expect (honest) and next steps per outcome

Notes 10 / 13 / 17: the standard misses on one L4 are TTFT of short requests queued behind long prefills. PD removes prefill chunks from
decode steps (TPOT) but **not the prefill queue**: GPU0 still prefills first come first served, and every request pays one KV transfer.
Length-aware routing attacks the queue directly (15c: standard 0.951 @ 520, relaxed 0.977 @ 800). So even a working PD may not beat it;
vLLM's own docs say PD does not improve throughput.

| 17b outcome | next |
|---|---|
| `push` works through `rate4`, KV GB/s ≳ 5 | run 17a (as is); compare with 15c at 520 / 800; if expired > 0, add `kv_extra: {kv_lease_duration: 120}` |
| `push` fails, `push-no-ipc` / `push-host-buf` work but slowly (~1 GB/s) | IPC / P2P missing in the sandbox (H1/H2). Expect PD worse than length-aware routing; run 17a with that variant only if the number is wanted for the report, else record the result |
| `pull` ≪ `push` | #52607 confirmed on L4: never use `NixlConnector` (the default) here; say so in the report |
| only `push-recompute` "works" | KV loads fail and are recomputed: not PD; record, do not run 17a |
| failures only at c64 / rate4 with large `prefill_s` | the prefill GPU saturates (H9), not the KV path: PD needs more prefill GPUs (3P+1D, note 17 §8), not a transport fix |
| `mooncake-tcp` works, NIXL does not | the 16a failure was SGLang-side or config; revisit note 18 with that |
| nothing works | record as a result ("vLLM 0.30.0 PD does not run on Modal 2 x L4", with the errors); a non-sandboxed host (RunPod / Lightning VM) would be the only next try |

## 9. Code map (what changed)

- `gateway/vllm_pd.py` (pure): spec keys (`pd_protocol: vllm`, `kv_connector`, `kv_extra`, `kv_load_failure_policy`, `kv_buffer_device`,
  `side_channel_port`, `host_ip`, `bootstrap_port`, `role_args`, `engine_env`), `--kv-transfer-config` per role, per-replica env,
  prefill / decode bodies, Mooncake params. `gateway/domain.py` delegates when `pd_protocol` is vllm; SGLang specs are unchanged.
- `gateway/vllm_pd_proxy.py`: router flows `vllm` (prefill, then decode with the returned params; 502 on prefill failure; the decode
  stream passed through) and `vllm-mooncake` (both at once, engine id from the bootstrap `/query`, 502 when prefill fails first). Log:
  `prefill_s`, `first_s`, `decode_first_s`, `kv`, `error`. `cli.route --pd-protocol sglang|vllm|vllm-mooncake`.
- `measure/adapters/replicas.py`: per-replica env (`role_engine_env`), the pd protocol must match the preset's kind.
- The matrix: `measure/domain/pd_vllm_matrix.py` (variants, stages, summaries, Prometheus, verdicts, table),
  `measure/adapters/pd_vllm_matrix.py` (probe, load, isolation), `cli/pd_vllm_matrix.py`, step `pd-vllm-matrix`.
- Fake engine: plays vLLM PD (`--kv-transfer-config`), a Mooncake bootstrap server, `/metrics`.
- Modal: `check --engine vllm` import-tests nixl (and, separate commit, mooncake in the vLLM venv) and greps `--kv-transfer-config`.
  NIXL pins: vLLM venv `nixl==1.4.1` (what vLLM 0.30.0 pins) via `vllm-requirements.txt` (rebuilds the vLLM venv layer); the SGLang
  venv gets `nixl==1.5.0` in a late non-failing layer on `feat/pd-debug` (note 18). Separate venvs, so the two pins do not meet.

## 10. Results of the matrix (17c, 2026-10-13) and the decision

*Light files: `results/runs/20261013-1741_session17c_pd-debug-vllm` (`pd-matrix/verdict.md`, `probe.json`, one `result.json` per variant). 17b
(`results/runs/20261012-2244_session17b_pd-debug-vllm`) is an empty run: both steps (`record`, `pd-vllm-matrix`) were skipped by the deadline guard (0 s of work).*

### 10.1 Measured

```
 variant                                                   verdict    detail
 push, pull, push-no-ipc, push-ipc-only, push-host-buf,    no start   all 8 NIXL variants: "Engine core initialization failed" (APIServer RuntimeError)
 pull-get-zcopy, push-recompute, push-lease120
 mooncake-tcp (vLLM MooncakeConnector over TCP)            degrades   ready 273 s; sequential 3/3, c4 8/8, c16 32/32 (TTFT p50 13.1 s), c64 3/64 ("no tokens")
```

- Engine logs of every NIXL variant: `UCX ERROR scandir(/sys/class/net) failed` -> `UCX endpoint create failed` -> `NIXL_ERR_BACKEND`. The engine dies at start, before any
  request, so none of the push / pull / host-buffer / lease / recompute knobs was ever exercised.
- GPU link (probe): peer access 0 <-> 1 True; GPU0 -> GPU1 copy 5.83 GB/s; GPU -> host 12.7 GB/s; host -> GPU 12.3 GB/s; CUDA IPC across processes True.
  The hardware path exists; the failure is in UCX / NIXL start-up.
- vLLM + Mooncake TCP starts but collapses under load: c16 works with a 13 s median TTFT, c64 returns tokens for 3 of 64 requests.
- Nothing was measured about vLLM PD capacity: 17a (`two-l4-pd-vllm`) never got a machine.

### 10.2 Inferred (not verified)

- The Modal gVisor sandbox has no `/sys/class/net`, which UCX needs to list network interfaces. Fits the error text; not checked inside the sandbox.
- Research (web only, no experiment): nobody reported the same error; UCX PR #4462 (a `SIOCGIFCONF` fallback) was closed unmerged on 2026-07-19. Untested workarounds:
  `UCX_TLS=cuda_copy,cuda_ipc,sm,self` with `UCX_NET_DEVICES=lo`; a fake `/sys/class/net`; a UCX build with the patch; asking Modal.

### 10.3 DECISION (owner, 2026-10-13)

**vLLM PD is NOT run any more.** Plan `two-l4-pd-vllm` (17a) was stopped before it got a machine; its header now reads "not run: blocked, see note 19". Reasons: NIXL cannot
start on Modal L4, and the only vLLM PD path that starts (Mooncake TCP) degrades under load; SGLang PD (note 18 section 7) already gives the PD number, and its limit is the
prefill queue, which a transport fix would not remove. The 4-GPU PD tests, if any, use SGLang + Mooncake with sticky prefill (PR #102, note 20).

# 17 — Prefill / decode disaggregation on 2 x L4 over PCIe (G3 layout E5, design)

*2026-10-12 · **Status: plan, not run.** Plan `two-l4-pd` (16a). Code: `src/gateway/` (policy `pd`), `src/measure/adapters/replicas.py`
(roles), `cli/route.py` (`--roles`, `--bootstrap-ports`). Image: `mooncake-transfer-engine` added to
`scripts/vendors/modal/sglang-requirements.txt` (not built). Every expected result below is a HYPOTHESIS until measured.*

## 1. Question

On two L4 (one container, Modal `--gpu L4:2`, PCIe only: no NVLink, no RDMA), does splitting prefill (GPU0) and decode (GPU1), with the
KV cache sent from GPU0 to GPU1 per request, serve more users at the SLO than the layouts of note 16? The 15a-c screens (1 seed, U 400 /
520 / 800 / 1100) put length-aware routing first (standard 0.951 at 520, relaxed 0.977 at 800) and TP 2 last. 1xL4 baseline (note 15):
standard edge about 240, relaxed between 260 and 560.

The point of the test (notes 10 / 11 / 13): the standard misses on one L4 are TTFT of short requests queued behind long prefills
(head-of-line). PD removes a different cost: prefill chunks slowing decode steps. It does not reorder the prefill queue, and it adds one KV
transfer per request. So the hypothesis to test is that **PD alone does not fix TTFT** and may make long prompts' TTFT worse.

## 2. How PD works in SGLang 0.5.20 (what is verified)

Sources: the `--help` of the exact build the runs use (`results/runs/20261009-1254_session4_quant-cache/sglang-help.txt`, Studio venv =
Modal image, sglang 0.5.20), the `server_args` dump of 15c (`validate/replica0.server.log`), and the source at tag
[`v0.5.20`](https://github.com/sgl-project/sglang/tree/v0.5.20) (read on GitHub; no sglang checkout or wheel exists on the laptop and
nothing was installed).

| topic | fact | source |
|---|---|---|
| role | `--disaggregation-mode {null,prefill,decode}`, default null | `--help`; `python/sglang/srt/arg_groups/fields/disagg.py` |
| transfer | `--disaggregation-transfer-backend {mooncake,nixl,ascend,fake,mori,mooncake_tcp}`, default `mooncake` | `--help`; `arg_groups/choices.py` |
| no RDMA | `mooncake_tcp` sets `MC_FORCE_TCP=1` (setdefault), switches to the `mooncake` backend and drops the IB device: Mooncake installs its TCP transport only | `arg_groups/pd_disaggregation_hook.py` L28-47; `distributed/device_communicators/mooncake_transfer_engine.py` |
| package | Mooncake backend: `from mooncake.engine import TransferEngine` = pip `mooncake-transfer-engine` (not a dependency of sglang, not in our venv); NIXL: pip `nixl` (UCX by default, `SGLANG_DISAGGREGATION_NIXL_BACKEND`) | same file; `disaggregation/nixl/conn.py`; `python/pyproject.toml` (no extra lists them) |
| bootstrap | `--disaggregation-bootstrap-port`, default 8998: an HTTP server on the **prefill** side only; two prefills on one host need two ports | `--help`; `disaggregation/common/conn.py` |
| IB device | `--disaggregation-ib-device` default None: Mooncake auto-discovers; if given, `/sys/class/infiniband` must exist | `--help`; `arg_groups/validation_hook.py` L357-413 |
| must match | decode raises if `page_size` or `kv_cache_dtype` differ from the prefill's ("Both servers must use the same --kv-cache-dtype value") | `disaggregation/common/conn.py` L881-896 |
| decode cache | decode forces radix cache off ("chunk cache") unless `--disaggregation-decode-enable-radix-cache` (experimental) | `pd_disaggregation_hook.py` |
| graphs | prefill drops the decode CUDA graph, decode drops the prefill graph; overlap scheduler stays on | `cuda_graph_hook.py` L634; `disaggregation/prefill.py` |
| health / warmup | each side warms up and answers `/health` alone (fake bootstrap host `2.2.2.2`, room 0): engines start independently | `disaggregation/utils.py` L48; `entrypoints/http_server.py` |
| timeouts | `SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT` 300 s, `..._WAITING_TIMEOUT` 300 s, heartbeat 5 s x 2 failures, engine init 60 s | `python/sglang/srt/environ.py` |
| defaults seen | `disaggregation_transfer_backend 'mooncake'`, `bootstrap_port 8998`, `num_reserved_decode_tokens 512`, `page_size 1` | 15c `server_args` (Modal image) |

**The router protocol** (verified in `sgl-model-gateway/bindings/python/src/sglang_router/mini_lb.py` and `src/routers/http/pd_router.rs`
at the tag): pick a prefill and a decode server; add `bootstrap_host` (the prefill's host), `bootstrap_port` (its bootstrap port) and
`bootstrap_room` (random int < 2^63) to the request JSON; send the **same** body to both at once; stream the decode response back. The
decode side asks `http://bootstrap_host:bootstrap_port/route` for the prefill's ranks (page size, KV dtype, TP, ZMQ address), then
receives the KV the prefill pushes. Works for `/generate`, `/v1/completions`, `/v1/chat/completions` (streaming included). The Rust
router reads the prefill response to the end and aborts decode if prefill fails.

**Router package:** `sglang-router` 0.3.2 (`python -m sglang_router.launch_router --pd-disaggregation --prefill URL [BOOTSTRAP_PORT]
--decode URL`, policies random / round_robin / cache_aware / power_of_two / …; the project is now "SGLang Model Gateway"). Not in our
venvs. The `smg-grpc-*` packages already in the venv are gRPC plumbing of that gateway, unrelated to HTTP PD.

## 3. What is NOT verified (hypotheses and unknowns)

- **Does the PyPI `mooncake-transfer-engine` wheel have the TCP transport and CUDA support?** `MC_FORCE_TCP` needs a build with
  `USE_TCP`; reading GPU memory over TCP needs its CUDA staging code. Unknown. It is also unknown whether the wheel (built for CUDA 12?)
  loads next to torch 2.13 / CUDA 13. First seen at the image build (import) and the smoke request (transfer), see §7.
- `mooncake_tcp` was added by an upstream PR whose e2e test plan was unchecked; the connection-pool fix (`MC_TCP_ENABLE_CONNECTION_POOL`)
  was not merged, so without the env var each transfer opens a new TCP connection (port exhaustion under load was reported). The plan sets
  `MC_TCP_ENABLE_CONNECTION_POOL=true` for both engines.
- Speed of the KV path. Per token, Qwen3-4B FP8 KV = 36 layers x 8 KV heads x 128 x 2 (K, V) x 1 byte = **72 KiB**: a 2k prompt (the
  mean) ~0.15 GB, a 4k prompt ~0.3 GB, an 8k prompt ~0.6 GB. GPU → host is PCIe 4.0 (~25 GB/s, config/hardware.yaml), then loopback
  TCP (a few GB/s, unmeasured), then host → GPU. Guess: 0.05-0.3 s per 4k prompt, against ~0.8 s of prefill at the measured 0.197
  ms/token. Whether SGLang overlaps the transfer of early chunks with the prefill of later ones (likely, not checked) decides how much of
  it shows in TTFT. The router log records `prefill_s` (prefill response done) and `first_s` (first decode byte) per request: the gap is
  the visible transfer + decode queue.
- `bootstrap_host` = `127.0.0.1` (the host of the prefill URL): the decode reaches the bootstrap server over loopback; Mooncake's own
  address is the container IP picked by SGLang. Both are on one host, so this should work; not tried.
- FP8 KV over PD: dtype equality is checked; no known bug for dense models; per-tensor KV scales (static, from the checkpoint) are the same
  on both sides. Not tried on sm89.
- NIXL (UCX `tcp` / `cuda_ipc` on one host) is the fallback backend; also untried and needs `pip nixl` (CUDA 12 / 13 variants).

## 4. Router: our gateway (policy `pd`) vs sglang-router

| | (a) sglang-router 0.3.2 | (b) `src/gateway` policy `pd` (chosen) |
|---|---|---|
| code | none in repo; launcher starts another binary | ~120 lines (domain: roles, `pick_pd`, `with_bootstrap`; adapters: two upstream calls) |
| image | new Rust wheel in a venv (version match with sglang 0.5.20 unverified) | none (bench venv: stdlib + httpx) |
| faithful | the reference implementation | same 3 fields, same "both at once, stream decode" flow as `mini_lb.py`; prefill read to the end and failure aborts decode as the Rust router does |
| comparable to 15a-c | other proxy, other overhead, own policies (cache_aware default) | the same proxy as 15a-c: router delay identical, same request log |
| measures | its metrics endpoint | `requests.router.jsonl`: prefill replica, `prefill_status`, `prefill_s`, `first_s`, room |

Chosen: **(b)**. The protocol is three JSON fields and two concurrent requests, so the extra code is small; it needs no new package for
the router; it keeps the router identical to 15a-c (only the layout changes); and its log answers this note's question directly (is TTFT
lost in prefill, or between prefill done and first decode token?). Details matching SGLang: the room is `random.getrandbits(63)`; the
prefill response is read fully and dropped (closing it early would abort the prefill); a prefill that fails before the first decode byte
returns 502 at once instead of letting decode wait 300 s; a body that is not a JSON object (GET `/v1/models`) goes to a decode replica
unchanged. Not supported (not used by the bench): batch requests (lists in `text` / `input_ids`), merging prefill logprobs into the
decode answer (`return_logprob`). Fallback: sglang-router can be added later as a cross-check if our numbers look odd.

## 5. Packages and image

- `scripts/vendors/modal/sglang-requirements.txt`: `mooncake-transfer-engine==0.3.13.post1` appended (latest on PyPI at writing, after
  the Studio freeze block). **Not built.** The Lightning Studio venv does not have it (PD runs on Modal only for now).
- No package for the router (bench venv unchanged). NIXL not added (fallback only).
- `scripts/vendors/modal/app.py` `check` now prints `mooncake ok | MISSING` and checks the `--disaggregation-*` flags.
- **Needs approval: image build check (CPU only, small cost):** `python scripts/vendors/modal/cli.py setup --models qwen3-4b-fp8` builds
  the new image on Modal's builder and is otherwise a no-op (the model is already on the Volume). If the wheel does not resolve with the
  pinned set, the build fails there, not in a GPU container.

## 6. Layout, code, run

```
 client (unchanged) ─► cli.route --policy pd ──┬─(same body + bootstrap_host/port/room)─► SGLang GPU0 --disaggregation-mode prefill
   streams the answer          request log     │                                          --disaggregation-bootstrap-port 8998
                                               └─(same body)──────────────────────────► SGLang GPU1 --disaggregation-mode decode
                                                    decode asks GPU0's bootstrap server ─► KV pushed GPU0 → host → TCP → GPU1
 both: FP8 weights + FP8 KV + chunked-prefill-size 256 (#4's winner, VALIDATE_FROM) + --disaggregation-transfer-backend mooncake_tcp
       env MC_TCP_ENABLE_CONNECTION_POOL=true, CUDA_VISIBLE_DEVICES=0 / 1
```

- Spec (`VALIDATE_REPLICAS` / experiment `replicas:`): `{"n": 2, "policy": "pd", "roles": ["prefill", "decode"], "transfer_backend":
  "mooncake_tcp", "bootstrap_port": 8998, "engine_env": {...}}`, optional `role_args` (`{"prefill": {flag: value}, "decode": {...}}`, on
  top of the shared flags; the four `--disaggregation-*` role flags belong to the launcher) and `ib_device`. Checked on the laptop
  (`gateway.domain.replica_spec`): unknown backend, missing role, duplicated flag, … fail before any GPU.
- Launcher: replica i = SGLang with the shared flags + `role_engine_args(spec, i)`; logs `replica0-prefill.server.log`,
  `replica1-decode.server.log`; then the router. Ready = both healthy, router healthy, then **one smoke request through the router**
  (non-streaming, 4 tokens): a broken KV path fails the run about a minute after load with both log tails in the error.
- Cleanup: each engine is its own process group (SIGTERM, then SIGKILL after 30 s), router first. `cleanup_engines` (`_lib.sh`) now also
  kills leftover `sglang::` worker processes (scheduler / detokenizer are renamed by setproctitle). Mooncake runs inside the engine
  processes (P2P handshake, no metadata server), so no extra process.
- Plan `config/plans/two-l4-pd.yaml`, session 16a: levels 400 / 520 / 800 / 1100, 1 seed (screen, same as 15a-c's screens), 10-min
  windows, deadline guard. 15c took 46 min of validate for these 4 levels; the cap is 1.6 h so the last level is not cut (1.1 h was too
  tight).

```
 python scripts/vendors/modal/cli.py session --plan two-l4-pd --session 16a --gpu L4:2 --hours 1.6
 GPU time ~1 h expected (cap 1.6 h) · Modal 2 x L4 + 8 CPU + 32 GB ~ $2.2/h (unverified) → ~$2.2, at most ~$3.5
 3 seeds later only if the screen says so: --env 'VALIDATE_REPEATS={"levels": [400, 520, 800, 1100], "seeds": [1, 2, 3]}'  (~3 h, ~$6.6)
 bigger prefill chunk (GPU0 has no decode to protect):
   --env 'VALIDATE_REPLICAS={"n": 2, "policy": "pd", "transfer_backend": "mooncake_tcp", "engine_env": {"MC_TCP_ENABLE_CONNECTION_POOL": "true"}, "role_args": {"prefill": {"chunked-prefill-size": 2048}}}'
```

## 7. Expectations (hypotheses, roofline)

The workload is **prefill-heavy**: mean 2004 prompt tokens, 96 output tokens, think time 351.5 s (note 12). Per user per second: 2004 /
(351.5 + R) ≈ 5.7 prompt tokens and 0.27 output tokens.

- **Prefill GPU** does all prefill alone: at the measured 0.197 ms/token (chunk 256, no prefix-cache credit), U users need U x 5.7 x
  0.197 ms per second = 45 % busy at U 400, 58 % at 520, 90 % at 800, > 100 % at 1100. Queueing theory: waiting grows like ρ / (1 - ρ),
  and short requests still queue behind long ones FCFS. Prefix-cache hits on GPU0 (multi-turn chat keeps its history there) lower this.
  Guess: standard holds at 400, borderline at 520, fails at 800; relaxed (TTFT limits 2-5x looser) holds to ~800.
- **Decode GPU** is lightly used: ~0.27 x U output tokens/s = 216 tokens/s at U 800, a batch of ~10-20 running requests. Every TPOT should
  be clean (no prefill chunks in its steps), so the TPOT part of misses (note 11: chunk-256 stalls on short answers) should vanish.
- **KV transfer** adds the non-overlapped part of 72 KiB/token over host TCP to every TTFT, most for long prompts.
- Net guess: PD ≈ length-aware or worse on standard (TTFT-bound), better on TPOT; 1P+1D wastes most of GPU1. The interesting variants
  are a bigger prefill chunk on GPU0 (cheaper prefill per token, no TPOT to protect) and more prefill than decode GPUs on 4 L4 (§8).

What would contradict it: `first_s - prefill_s` near zero and standard >= 0.90 at 800 (prefill is not the bottleneck); or many 502 /
timeouts (the KV path, not the scheduling, limits).

## 8. Later: 4 x L4 (designed, no plan yet)

The same spec and code take any ratio; only `n`, `gpus`, `roles` change (prefill k gets bootstrap port 8998 + k; the router picks the least
loaded prefill and the least loaded decode independently; Modal `--gpu L4:4` gives 16 cores / 64 GB):

```
 1P+3D  {"n": 4, "policy": "pd", "roles": ["prefill", "decode", "decode", "decode"], ...}    decode-heavy workloads; wrong for ours
 2P+2D  {"n": 4, "policy": "pd", "roles": ["prefill", "prefill", "decode", "decode"], ...}   prefill ports 8998, 8999
 3P+1D  {"n": 4, "policy": "pd", "roles": ["prefill", "prefill", "prefill", "decode"], ...}  matches the prefill:decode work ratio here
```

By §7's numbers our workload wants about 3P+1D (one L4 decodes ~1000+ users' worth of output; prefill needs ~1 L4 per ~900 users at
chunk 256). Open points before writing those plans: a prefill picker that keeps a conversation on one prefill (prefix cache; least-loaded
breaks it, like round robin in note 16) or a length-aware prefill picker (long prompts to their own prefill GPU: PD + E4 combined), the
decode KV pool when one GPU holds every running request, and the cost (~$4.4/h for 4 x L4).

## 9. Risks and how we would know early

| risk | first sign | when / cost |
|---|---|---|
| wheel does not install with the pinned set (CUDA 12 vs 13, deps) | image build fails | CPU build check, before any GPU |
| wheel has no TCP / CUDA transport | engine start: Mooncake init error (60 s init timeout) in `replica*-*.server.log`, or the smoke request 502 / timeout | ~5-10 min of the run (model load + smoke), ~$0.3 |
| KV transfer works but is slow | router log: `first_s - prefill_s` large; TTFT up vs 15c | first level |
| port / connection exhaustion under load | `Cannot assign requested address`, "session not alive" in the logs, failed requests at high U | higher levels; env var set against it |
| decode KV pool full at high U | retractions in the decode log, TPOT spikes | 1100 |
| 2 engines + router + client on 8 cores | client lag p99 > 50 ms (report flags it) | any level |
| the transfer silently corrupts KV | canary / answers differ from greedy reference | report step |

## 10. Decisions for the owner

1. Router (b) = our gateway with policy `pd` (not sglang-router). 2. Transfer `mooncake_tcp` (NIXL as fallback). 3. Same engine flags on
both sides (chunk 256 on the prefill GPU too) for a clean comparison with 15a-c; a chunk-2048 prefill variant only as a second run.
4. 1-seed screen first. 5. Approvals needed: the image build check (CPU), then the 16a GPU run (~1 h, cap 1.6 h, ~$2.2-3.5).

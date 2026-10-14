# 18 — Why the PD KV transfer failed on 2 x L4 (16a), and the debug matrix that finds a working setting

*2026-10-12 · **Status: 16b and 16d run, results in section 7 (16c NIXL not run).** Sections 1-6 are the plan and its hypotheses as written before the runs. Plans `pd-debug` (16b, Mooncake TCP + fake, main matrix) and `pd-debug-nixl` (16c, NIXL,
needs an image change). Code: `measure/domain/pd_debug.py` (variants, stream check, log scan, verdicts, table), `measure/adapters/pd_debug.py`
(runner), `cli/pd_debug.py`, `scripts/steps/pd-debug.sh`; `ReplicaSet.wait_ready(smoke=False)` and `ReplicaSet.restart(i)`. Every cause
below was a HYPOTHESIS until 16b ran (verdicts in section 7); the facts are quoted from the 16a logs and from the source of the exact versions we run.*

## 1. Question

16a (plan `two-l4-pd`, note 17: SGLang 0.5.20, prefill GPU0 / decode GPU1 in one Modal container, `mooncake_tcp`, mooncake-transfer-engine
0.3.13.post1) started fine, then the KV transfer broke under load. Why, and which setting carries the KV cache without errors at
sequential, 4, 16 and 64 concurrent requests? If none does, PD on the Modal L4 sandbox is infeasible: that is a result too.

## 2. What 16a shows (logs on the Volume: `runs/20261012-1754_session16a_two-l4-pd/validate/`)

```
 10:56:23  both engines start; Mooncake: "Transfer Engine RPC using P2P handshake, listening on 172.20.8.79:15822" (prefill)
           / ":15047" (decode), "TcpTransport: listen on port 15157", "MC_FORCE_TCP is set, using TCP transport only"
           bootstrap: "CommonKVBootstrapServer started successfully on 127.0.0.1:8998"
 10:59:03  prefill ready · 10:59:33 decode ready · 10:59:35 smoke request sent through the router
 11:01:24  prefill runs the smoke request for the first time ("Prefill batch, #new-seq: 1, #new-token: 14"): router prefill_s 109.6 s
 11:01:35  2nd request: prefill_s 10.8 s · from then on 0.2-1.5 s
 11:01:57  load starts (U 400): prefill #queue-req up to 38, ~87k pending tokens; decode "#transfer-req: 36", token usage 0.42
 11:05:05  after 257 requests served through PD (router rows t < 573 s), within 5 ms:
             W1012 11:05:05.025914 tcp_transport_lane_impl.h:1330] TCP lane queue-full rejection count: 1
             ... 2, 4, 8, ... 256 ...
             W1012 11:05:05.030352 tcp_transport_lane_impl.h:1330] TCP lane queue-full rejection count: 512
             [11:05:05] Session 172.20.8.79:15047 failed.
             [11:05:05] Prefill transfer failed ... KVTransferError(bootstrap_room=695013950328465153): Failed to send kv chunk of
                        695013950328465153 to 172.20.8.79:32373
 11:05:05- then 447 x "Decode instance could be dead, remote mooncake session 172.20.8.79:15047 is not alive" (prefill) and
 11:10:45  448 x "Failed to get kvcache from prefill instance, it might be dead" (decode, the same rooms); never recovers
```

- Not seen in either log: `Cannot assign requested address`, `ASIO exception`, `Bad address`, a `Traceback`, any timeout. The Mooncake C++
  (glog) lines ARE in the engine logs ("WARNING: Logging before InitGoogleLogging() is written to STDERR"; our Engine sends stderr to the
  log), so their absence is real, not a capture gap.
- Both engines stayed alive (health 200, decode kept logging "Decode batch").
- The router log `requests.router.jsonl` has **576 rows, all `status 200` / `prefill_status 200`**, including the 319 failed ones (median
  total 0.32 s: fail-fast). SGLang reports the failure *inside* the stream; neither our router nor the bench client
  (`measure/adapters/client.py`) look there: the client records status `ok` with no tokens (the SLO math counts that as a miss,
  `measure/domain/metrics.py`, but error counts say 0). The matrix's probe looks (`classify_stream`: `error` object, finish_reason abort,
  empty answer, no `[DONE]`).

## 3. Hypotheses, ranked (evidence, and what the source of our exact versions says)

**H1 (most likely): the Mooncake TCP per-peer queue overflows on one transfer made of thousands of 1 KiB slices.** Source, Mooncake
`v0.3.13.post1` `tcp_transport.cpp` / `tcp_transport_lane_impl.h`: each request of a `batch_transfer_sync` is ONE slice (no merging); per
peer the TCP transport keeps `MC_TCP_LANES_PER_PEER` = 4 connections, a queue of `MC_TCP_MAX_QUEUED_TRANSFERS_PER_PEER` = 1024 slices and
`MC_TCP_MAX_PENDING_ADMISSIONS_PER_PEER` = 1024 more that wait at most `MC_TCP_ADMISSION_TIMEOUT_MS` = 1000 ms; beyond that a slice is
rejected `QUEUE_FULL` (the log line, doubling counter). SGLang 0.5.20 (`disaggregation/mooncake/conn.py` `_send_kvcache_generic`) sends one
chunk as ONE batch of `contiguous blocks x 36 layers x 2 (K, V)` slices. With `page_size 1` (our default) a block is a run of contiguous
token slots, a slice is 8 heads x 128 x 1 byte = **1 KiB**, and a fragmented KV pool turns a 256-token chunk into up to 256 x 72 = 18,432
slices > 2,048. Fits the evidence: the first 257 requests were fine (fresh, contiguous pool), then one burst of 512+ rejections in 5 ms (one
big batch), exactly at load. Fixes to test: deeper queue (env, max 65535), `--page-size 16` (up to 16x fewer slices; must match on both
sides), `SGLANG_MOONCAKE_MAX_TRANSFER_BATCH_INDICES` = 16 (SGLang splits a transfer into batches of <= 16 indices, <= 1,152 slices).

**H2 (certain, the amplifier): one failed batch blacklists the decode session forever.** SGLang 0.5.20 `mooncake/conn.py`: on `ret != 0`
`self.failed_sessions.add(...)` after ONE failure ("Failures should never happen if the session is not dead"); every later chunk for that
session short-circuits to "Decode instance could be dead ... is not alive". Cleared only when the decode re-registers its KV args, or by
`SGLANG_ENABLE_FAILED_SESSION_PROBE=1` (off by default; probes every `SGLANG_FAILED_SESSION_PROBE_INTERVAL_S` = 30 s via
`TransferEngine.send_probe`, which exists in Mooncake 0.3.13.post1's Python binding). Maintainers call this by design
([sglang #13054](https://github.com/sgl-project/sglang/issues/13054)). So 448 errors = 1 real failure + 447 consequences; a single transient
failure must not be read as "the transport never works".

**H3 (unlikely in this version): ephemeral-port exhaustion from connection churn.** [sglang #23272](https://github.com/sgl-project/sglang/issues/23272)
(2 x L40S, SGLang 0.5.8-0.5.10, our three error lines at ~4 req/s, closed stale) had a reporter with "TcpTransport::startTransfer ...
connect: Cannot assign requested address"; the only reported workaround was `--disaggregation-transfer-backend nixl`. In 0.3.13.post1 the
connection pool is **on by default** (`bool enable_connection_pool_ = true` in `tcp_transport.h`; the env var only turns it off with
`0/false/no`), so the `MC_TCP_ENABLE_CONNECTION_POOL=true` of plan two-l4-pd was a no-op, and 16a has no address error. Tested anyway
(variant `tcp-pool-off` = the old one-connection-per-transfer path) with socket counts (TIME_WAIT) and a sysctl widening attempt.

**H4 (unlikely): host binding (bootstrap 127.0.0.1 vs Mooncake on the container IP 172.20.8.79).** 257 transfers went through with exactly
this layout. In P2P-handshake mode Mooncake ignores `MC_TCP_BIND_ADDRESS` (only read in the "new RPC mapping" branch of
`transfer_engine_impl.cpp`); its host is SGLang's `get_local_ip_auto()`, which honours `SGLANG_HOST_IP` (`utils/network.py`). Variant
`tcp-loopback` moves Mooncake + ZMQ to 127.0.0.1.

**H5 (unlikely as the trigger): timeouts / heartbeat.** Defaults: `MC_TRANSFER_TIMEOUT` 30 s per batch (`transfer_engine_py.cpp`),
`MC_TCP_STATUS_TIMEOUT_SEC` / `MC_TCP_PROGRESS_TIMEOUT_SEC` 30 s, admission 1 s, `SGLANG_DISAGGREGATION_HEARTBEAT_INTERVAL` 5 s x
`..._MAX_FAILURE` 2, `..._WAITING_TIMEOUT` / `..._BOOTSTRAP_TIMEOUT` 300 s (`environ.py`). 16a logged no timeout; the decode's "it might be
dead" arrives in the same second as the prefill's failure (it reports the prefill's KVPoll.Failed, not a missed heartbeat). The 1 s
admission timeout can turn a big batch into a QUEUE_TIMEOUT failure, so it is raised in `tcp-queue` / `tcp-fix` too.

**H6 (not a cause of the failure; a startup cost): the first request waited 109.6 s, the second 10.8 s.** Both engines were healthy; the
prefill only ran the request after its bootstrap (decode registration + pre-allocation). 110 s is also what the first CUDA-graph shape
took at capture (FP8 Triton JIT). Probably first-use JIT / handshake; the matrix gives the first sequential request 300 s and records it.
No staggered-start variant: the engines start independently by design (note 17 §2) and 16a's failure came 3.5 min into the load.

**H7 (part of H1): KV page size / FP8 / chunk 256.** FP8 KV and dtype matching worked (257 OK). Page 1 matters through H1. Chunk 256 means
more, smaller batches per request (it does not make one batch bigger); left as in 16a.

**H8 (unknown): the gVisor network stack of the Modal sandbox.** Loopback TCP throughput and socket limits are unmeasured. Mooncake #602
says the TCP transport first needed DRAM (VRAM gave "Bad address") and that single-node PD "requires RDMA devices"; 0.3.13.post1 copies
GPU memory with `cudaMemcpyAsync` per slice (`tcp_transport_session_impl.h`), and 16a proved VRAM over TCP works. The matrix records
socket states every 5 s and whether `/proc/sys/net/ipv4/ip_local_port_range` / `tcp_tw_reuse` can be written. [Mooncake #602](https://github.com/kvcache-ai/Mooncake/issues/602),
[#519](https://github.com/kvcache-ai/Mooncake/issues/519) and [sglang #37022](https://github.com/sgl-project/sglang/issues/37022) are RDMA /
GDR cases with the same message text and no fix: not our path.

## 4. The matrix (one Modal 2 x L4 container, ~45 min)

Per variant: a fresh prefill + decode pair (+ router, policy pd) → ready? → 3 sequential requests (the 3rd ~3.2k tokens) → waves of 2 / 4 /
8 / 16 concurrent (2 waves each) and 64 (3 waves), 25 % of each wave ~3.2k-token prompts, the rest ~60 tokens, 32 output tokens → 60 s
open loop at 4 req/s (the #23272 rate; 16a died after ~260 requests at ~1.4 req/s with 2k-token prompts on average) → stop, kill leftover
`sglang` / router processes, wait until both GPUs are below 1 GB. Every prompt starts with its request id (no prefix-cache hit). The
concurrency levels are the in-flight cap: the probe is the only client, so N concurrent = at most N PD requests in flight at the router.

**Differs from the measured config (on purpose):** `--disable-cuda-graph` (saves ~2 min of capture per start; the failure is in the
transfer, not in compute; TTFT here is NOT comparable with 15a-c / 16a) and `--max-running-requests 128`. Rest = 16a (FP8 weights + FP8 KV
+ chunk 256 + best.env, `VALIDATE_FROM`).

| variant (order = priority) | change | proves |
|---|---|---|
| `fake` | `--disaggregation-transfer-backend fake` | router + PD protocol + flags work with no KV transfer (answers are garbage, the stream must complete) |
| `tcp-base` | 16a as it ran | reproduces? at which level; then **restarts the decode alone** and sends 3 more: does re-registration clear the failed session (H2) |
| `tcp-fix` | page 16 + deep queue + failed-session probe | the candidate for a 16a rerun (all H1 + H2 fixes at once) |
| `tcp-queue` | queue / pending 65535, admission 60 s, 8 lanes | H1 via Mooncake only |
| `tcp-page16` | `--page-size 16` both sides | H1 via fewer slices only |
| `tcp-batch16` | `SGLANG_MOONCAKE_MAX_TRANSFER_BATCH_INDICES=16` | H1 via SGLang batch splitting only |
| `tcp-probe` | `SGLANG_ENABLE_FAILED_SESSION_PROBE=1`, every 5 s | H2: failures stay isolated, later phases recover |
| `tcp-loopback` | `SGLANG_HOST_IP=127.0.0.1` | H4 |
| `tcp-timeouts` | every transfer / heartbeat timeout loosened | H5 |
| `tcp-pool-off` | `MC_TCP_ENABLE_CONNECTION_POOL=false` | H3: churn → TIME_WAIT, "Cannot assign requested address"? |
| `mooncake-auto` | backend `mooncake`, no `MC_FORCE_TCP` | auto-discovery without RDMA NIC (source: installs TCP anyway) |
| 16c `nixl-ucx` · `nixl-ucx-tcp` · `nixl-ucx-page16` | NIXL (UCX default / `UCX_TLS=tcp,cuda_copy,self` / page 16) | the community workaround; separate plan, image change |

**How to read `pd-debug/summary.md`:** one row per variant: verdict, ready seconds, `ok/n` for `sequential`, each `c<N>`, `rate`, TTFT p50
at c64, counts of `queue-full` and `Session ... failed` lines, the first error text. Verdicts: `OK` (every phase clean) · `FAILS at <phase>`
(first phase with an error; `(recovers)` = a later phase or the decode restart was clean) · `SEQUENTIAL FAILS` · `NO START` · `ABORTED` (the
8-min variant bound) · `SKIPPED (deadline | nixl._api: ...)`. Below the table: each engine log's first failure line with the 6 lines
before it, socket maxima, and (Container) whether sysctl writes worked. Raw: `<variant>/requests.jsonl`, `result.json`, the three logs.

**What to do next, per outcome:**

| outcome | meaning | next |
|---|---|---|
| `fake` fails | our router / flags / protocol | fix the gateway before anything else |
| `fake` OK, every tcp variant fails at `sequential` | transport broken in the sandbox (16a's 257 OK says unlikely) | 16c NIXL; else record "PD infeasible on Modal L4" |
| `tcp-base` fails under load, `tcp-page16` / `tcp-batch16` / `tcp-queue` OK | H1 confirmed (which knob is enough) | rerun 16a with `tcp-fix`'s settings (role-free: shared `page-size` + `engine_env`) |
| only `tcp-probe` / `tcp-fix` "recovers" | H1 still fires, H2 keeps it contained | prefer the H1 fix; keep the probe as a safety net |
| `tcp-base` restart clean | H2 confirmed: a decode restart clears it | nothing to ship; explains 16a's cascade |
| `tcp-loopback` / `tcp-timeouts` alone fix it | H4 / H5 | rerun 16a with that env |
| `tcp-pool-off` shows TIME_WAIT growth / address errors, the others not | H3 is the old-version problem (#23272), not ours | keep the pool on (default) |
| `tcp-base` does not fail at all (60 s at 4 req/s was not enough) | not reproduced in a short probe | use `tcp-fix` for the 16a rerun anyway (it only removes limits) and watch its log; longer stress only if it fails again |
| nothing works, NIXL OK (16c) | Mooncake TCP unusable here | 16a rerun with `transfer_backend: nixl` |
| nothing works, NIXL too | PD infeasible on the Modal L4 sandbox | record it as a result (CHANGELOG + note 17 §9), go on with length-aware routing |

## 5. Run, cost, gates

```
 16b  python scripts/vendors/modal/cli.py session --plan pd-debug --session 16b --gpu L4:2 --hours 0.9
      11 variants x ~4 min (start ~1 min without CUDA graphs, probes ~2.5 min, stop) + container ~3 min ≈ 45 min
      ~$2.2/h (unverified) → ~$1.7, cap 0.9 h ~ $2.0; variants that no longer fit are SKIPPED, a rerun with the same --id resumes
 16c  (after the gate) python scripts/vendors/modal/cli.py session --plan pd-debug-nixl --session 16c --gpu L4:2 --hours 0.4
      3 variants ~15 min ~ $0.6, cap ~ $0.9
```

- Image change (own commit, `scripts/vendors/modal/app.py`): a LATE layer `uv pip install --no-deps nixl==1.5.0 nixl-cu12==1.5.0
  nixl-cu13==1.5.0 || echo 'nixl install FAILED'`. Only that layer rebuilds (CPU, ~1-2 min) at the next `modal run` of anything, including
  16b; it never fails the build. PyPI (2026-09-30): `nixl` is a shim that imports `nixl_cu13` when torch is CUDA 13; the cu13 wheel
  (cp312, manylinux_2_28, 59 MB) bundles UCX (incl. `libuct_cuda`, `libucm_cuda`), libibverbs and libnuma, so no new apt package (the
  Mooncake ones are already there). `--no-deps`: nixl-cu1x need only torch + numpy, already pinned. Unverified: loading next to torch
  2.13 / CUDA 13.0 on driver 610, UCX `cuda_ipc` / shared memory inside gVisor (hence the `UCX_TLS=tcp,...` variant).
- **Gate for 16c:** `python scripts/vendors/modal/cli.py check --gpu L4:2` (~$0.05) must print `nixl ok`; otherwise the 16c variants are
  skipped with the import error (no crash).
- 16b needs no gate beyond the rebuild of that one layer (nixl optional).
- Before running: `make ci` + `make dry PLAN=pd-debug SESSION_NO=16b` (done for this PR on the fake engine: 11 / 11 variants OK).

## 6. Side findings

- `MC_TCP_ENABLE_CONNECTION_POOL=true` (plan two-l4-pd, note 17 §3 / §6) is a no-op in Mooncake 0.3.13.post1: pooling is the default.
- The router log shows an aborted PD request as a 200, the bench client as status `ok` with zero tokens (§2): attainment counts it as a
  miss, but "errors" stay 0. Follow-up before the next PD capacity run: mark in-stream errors (`error` chunk / finish_reason abort) as
  failures in the client (`classify_stream` is the reference).

## 7. Results (2026-10-12: 16b debug matrix, 16d capacity rerun)

*Light files: `results/runs/20261012-2108_session16b_pd-debug` (`pd-debug/summary.md`, one `result.json` per variant) and
`results/runs/20261012-2244_session16d_two-l4-pd`. Logs and per-request files are on HF (`push.log`).*

### 7.1 16b: the debug matrix (measured; matrix 1783 s on 2 x L4)

```
 variant        verdict                      ready s   c64 ok     rate 4 rps (60 s)   note
 fake           NO START                     -         -          -                   SGLang arg-resolution traceback at launch; cause not analysed
 tcp-base       OK (the 16a settings)        133       192/192    240/240             16a failure NOT reproduced
 tcp-fix        OK (page 16 + queue + probe) 69        192/192    240/240
 tcp-queue, tcp-page16, tcp-batch16, tcp-probe, tcp-timeouts, mooncake-auto
                OK                           64-131    192/192    240/240
 tcp-loopback   FAILS at c64 (recovers)      68        191/192    240/240             1 x HTTP 502 "decode replica 1 unreachable: ReadError"
 tcp-pool-off   FAILS at c64                 64        112/192    0/240               prefill "connect: Cannot assign requested address"; decode "Failed to get kvcache"
```

- Measured: 9 of 11 variants pass every phase (sequential, c2-c64, 60 s at 4 req/s) with 0 `queue-full` and 0 `Session failed` lines, including `tcp-base`
  = the 16a settings. The 16a collapse (after ~260 requests, queue-full burst) did not reproduce in this short probe. The probe is lighter than the real
  load (<= 64 in flight, 60 s), so H1 is neither confirmed nor refuted.
- Measured: with the connection pool OFF, the one-connection-per-transfer path fails with `Cannot assign requested address` at c64 (H3 is real for that path; the
  default has the pool ON). `tcp-loopback` lost one request (router 502).
- Not measured: `fake` never started, so the router and PD protocol were not isolated; 16c (NIXL) was not run.
- Cause of the `fake` NO START (found 2026-10-14 in the SGLang 0.5.20 wheel, `arg_groups/pd_disaggregation_hook.py`): a prefill
  server asserts `disaggregation_transfer_backend != "fake"` at launch; `fake` is a decode-only backend. Both sides instead take
  `FakeKVSender` / `FakeKVReceiver` for any request whose `bootstrap_host` is `2.2.2.2` (`disaggregation/utils.py`), whatever their
  backend. Fix: the variant now keeps `mooncake_tcp` and sets `fake_transfer: true` (router `--fake-transfer` sends that host);
  `transfer_backend: fake` with a prefill role is refused on the laptop, and the fake engine asserts like SGLang. Not rerun on a GPU.

### 7.2 16d: PD capacity rerun with the `tcp-fix` settings (measured)

Plan `two-l4-pd`, session 16d: SGLang 0.5.20, prefill GPU0 / decode GPU1, `mooncake_tcp`, `--page-size 16`, queue / pending 65535, admission 60 s, failed-session probe
every 5 s, router policy `pd`; U 400 / 520 / 800 / 1100, 1 seed. Validate 3289 s.

```
 attainment        U=400   U=520   U=800   U=1100        requests n
 strict            0.321   0.117   0.000   0.000         757 / 875 / 995 / 1077
 standard          0.569   0.243   0.000   0.000
 relaxed           0.779   0.393   0.000   0.000
```

From the replica logs and `requests.router.jsonl` (measured, 1 seed):

- **The KV transfer is not the cause.** Router `first_s - prefill_s` ~ 0.03 s: once a request is prefilled the first token follows almost at once.
- **The single prefill GPU queues.** `prefill_s` p50: 0.9-4 s at U 400-520, 85-315 s at U >= 800, with 150-420 requests waiting. Prefill speed peaks at ~5.5k tok/s while the
  mean load is 1.5-3.2k tok/s, so bursts and long prompts (head of line) build a queue that one GPU drains slowly.
- **First 5 min:** 40 requests at once, `prefill_s` p50 8 s.
- **Prefix-cache hit 4.8 %** (non-PD layouts ~15 %): policy `pd` is least-loaded, so a session's turns do not return to the same prefill GPU. Sticky prefill is the fix
  proposed in note 20 (PR #102); not tested here.
- **Decode side:** KV pool 0.79 full with 72-77 `transfer-req` waiting near the end; from minute 45, 29-57 requests failed.
- 16d is much worse than 15a-c (standard 0.895-0.951 at U 400 / 520).

Inferred, not tested: the main loss is prefill capacity (one GPU does all prompt work, plus lost prefix reuse); the late failures come from a decode pool that stays
full once the prefill queue has built up. A 2P+2D layout or sticky prefill would test it. Owner decision (note 19 section 10): any further PD test uses SGLang +
Mooncake with sticky prefill on 4 GPUs, not vLLM.

### 7.3 Side findings

- Client bug still open: in-stream errors are counted as `ok` with zero tokens (section 6); 16d's failed requests show in the logs, not in the `errors` count.
- 16c (NIXL for SGLang) was not run.

# PD debug matrix (note 18)

| variant | verdict | ready s | seq ok | c2 | c4 | c8 | c16 | c64 | rate ok | ttft p50 (last level) | queue-full | session failed | first error |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fake | NO START | - | - | - | - | - | - | - | - | - | 0 | 0 | ang/launch_server.py", line 29, in run_server
    server_args.resolve_once()
  File "/opt/sglang/lib/python3.12/site-pac |
| tcp-base | OK | 133.10 | 3/3 | 4/4 | 8/8 | 16/16 | 32/32 | 192/192 | 240/240 | 7.03 | 0 | 0 | - |
| tcp-fix | OK | 69.40 | 3/3 | 4/4 | 8/8 | 16/16 | 32/32 | 192/192 | 240/240 | 6.77 | 0 | 0 | - |
| tcp-queue | OK | 66.50 | 3/3 | 4/4 | 8/8 | 16/16 | 32/32 | 192/192 | 240/240 | 8.06 | 0 | 0 | - |
| tcp-page16 | OK | 130.80 | 3/3 | 4/4 | 8/8 | 16/16 | 32/32 | 192/192 | 240/240 | 8.90 | 0 | 0 | - |
| tcp-batch16 | OK | 69.40 | 3/3 | 4/4 | 8/8 | 16/16 | 32/32 | 192/192 | 240/240 | 12.54 | 0 | 0 | - |
| tcp-probe | OK | 65.90 | 3/3 | 4/4 | 8/8 | 16/16 | 32/32 | 192/192 | 240/240 | 8.17 | 0 | 0 | - |
| tcp-loopback | FAILS at c64 (recovers) | 67.90 | 3/3 | 4/4 | 8/8 | 16/16 | 32/32 | 191/192 | 240/240 | 6.85 | 0 | 0 | HTTP 502: {"error": "decode replica 1 unreachable: ReadError"} |
| tcp-timeouts | OK | 63.80 | 3/3 | 4/4 | 8/8 | 16/16 | 32/32 | 192/192 | 240/240 | 7.22 | 0 | 0 | - |
| tcp-pool-off | FAILS at c64 | 64.30 | 3/3 | 4/4 | 8/8 | 16/16 | 32/32 | 112/192 | 0/240 | 5.86 | 0 | 1 | Decode transfer failed for request rank=0 decode_req.req.rid='18a1db17be4c4fd3902c99138b411344' decode_req.req.bootstrap |
| mooncake-auto | OK | 68.40 | 3/3 | 4/4 | 8/8 | 16/16 | 32/32 | 192/192 | 240/240 | 6.76 | 0 | 0 | - |


## fake: NO START
- run error: `ang/launch_server.py", line 29, in run_server
    server_args.resolve_once()
  File "/opt/sglang/lib/python3.12/site-packages/sglang/srt/server_args.py", line 281, in resolve_once
    run_resolution_pipeline(self)
  File "/opt/sglang/lib/python3.12/site-packages/sglang/srt/arg_groups/pipeline.py", l`
- replica0-prefill.server.log first error: `Traceback (most recent call last):`
    - before: `/opt/sglang/lib/python3.12/site-packages/sglang/launch_server.py:71: UserWarning: 'python -m sglang.launch_server' is still supported, but 'sglang serve' is the recommended entrypoint.`
    - before: `Example: sglang serve --model-path <model> [options]`
    - before: `warnings.warn(`
    - before: `[1;33m'--disable-cuda-graph' is deprecated and will be removed in a future release. Use '--cuda-graph-backend-{decode,prefill}=disabled' instead.[0m`
    - before: `[2026-10-12 14:14:22] kill_process_tree called: parent_pid=227, include_parent=False, pid=227`

## tcp-pool-off: FAILS at c64
- replica0-prefill.server.log first error: `E1012 15:08:19.097640  2168 tcp_transport.cpp:666] TcpTransport::getConnection failed to create connection to 172.20.1.192:15069. Error: connect: Cannot assign requested address`
    - before: `[2026-10-12 15:08:18] Prefill batch, #new-seq: 1, #new-token: 256, #cached-token: 0, token usage: 0.06, #running-req: 0, #queue-req: 2, #pending-token: 1117, #bootstrap-req: 0, #inflight-req: 13, #opt`
    - before: `[2026-10-12 15:08:18] Prefill batch, #new-seq: 1, #new-token: 256, #cached-token: 0, token usage: 0.07, #running-req: 0, #queue-req: 2, #pending-token: 861, #bootstrap-req: 0, #inflight-req: 13, #opti`
    - before: `[2026-10-12 15:08:18] Prefill batch, #new-seq: 1, #new-token: 256, #cached-token: 0, token usage: 0.07, #running-req: 0, #queue-req: 2, #pending-token: 605, #bootstrap-req: 0, #inflight-req: 13, #opti`
    - before: `[2026-10-12 15:08:18] Prefill batch, #new-seq: 1, #new-token: 256, #cached-token: 0, token usage: 0.07, #running-req: 0, #queue-req: 1, #pending-token: 349, #bootstrap-req: 0, #inflight-req: 13, #opti`
    - before: `[2026-10-12 15:08:18] Prefill batch, #new-seq: 2, #new-token: 256, #cached-token: 7, token usage: 0.07, #running-req: 0, #queue-req: 0, #pending-token: 86, #bootstrap-req: 0, #inflight-req: 14, #optim`
    - before: `[2026-10-12 15:08:18] Prefill batch, #new-seq: 2, #new-token: 79, #cached-token: 7, token usage: 0.07, #running-req: 0, #queue-req: 0, #pending-token: 0, #bootstrap-req: 0, #inflight-req: 16, #optimis`
- replica1-decode.server.log first error: `[2026-10-12 15:08:19] Decode transfer failed for request rank=0 decode_req.req.rid='d0d8ff068b8c45f88058591b5f3e5fed' decode_req.req.bootstrap_room=6787260995167898078 with exception KVTransferError(bootstrap_room=6787260995167898078): Failed to get kvcache from prefill instance, it might be dead`
    - before: `[2026-10-12 15:08:14] INFO:     127.0.0.1:41469 - "POST /v1/chat/completions HTTP/1.1" 200 OK`
    - before: `[2026-10-12 15:08:14] INFO:     127.0.0.1:56180 - "POST /v1/chat/completions HTTP/1.1" 200 OK`
    - before: `[2026-10-12 15:08:16] Decode batch, #running-req: 3, #token: 18821, token usage: 0.09, pre-allocated usage: 0.08, #prealloc-req: 0, #transfer-req: 18, #retracted-req: 0, cuda graph: False, gen through`
    - before: `[2026-10-12 15:08:16] INFO:     127.0.0.1:10081 - "POST /v1/chat/completions HTTP/1.1" 200 OK`
    - before: `[2026-10-12 15:08:17] INFO:     127.0.0.1:16187 - "POST /v1/chat/completions HTTP/1.1" 200 OK`
    - before: `[2026-10-12 15:08:19] Decode batch, #running-req: 1, #token: 14157, token usage: 0.07, pre-allocated usage: 0.07, #prealloc-req: 0, #transfer-req: 16, #retracted-req: 0, cuda graph: False, gen through`
- router.server.log first error: `Traceback (most recent call last):`
    - before: `router pd on http://127.0.0.1:17217 → http://127.0.0.1:17472, http://127.0.0.1:61488`
    - before: `router stopped: {'policy': 'pd', 'in_flight': [0, 0], 'served': [495, 495], 'long_sent': 0, 'roles': ['prefill', 'decode']}`
    - before: `Exception in callback StreamReaderProtocol.connection_made.<locals>.callback(<Task cancell...pters.py:313>>) at /usr/local/lib/python3.12/asyncio/streams.py:248`
    - before: `handle: <Handle StreamReaderProtocol.connection_made.<locals>.callback(<Task cancell...pters.py:313>>) at /usr/local/lib/python3.12/asyncio/streams.py:248>`
- sockets (max while probing): {'established': 396, 'time_wait': 0, 'close_wait': 3, 'listen': 20, 'syn_sent': 1, 'total': 417}

## Container

```
{
  "experiment": "results/runs/20261009-1254_session4_quant-cache/configs/capacity-best.yaml",
  "engine_args": {
    "attention-backend": "flashinfer",
    "sampling-backend": "flashinfer",
    "enable-mixed-chunk": true,
    "kv-cache-dtype": "fp8_e4m3",
    "chunked-prefill-size": 256
  },
  "probe": {
    "sequential": 3,
    "levels": [
      2,
      4,
      8,
      16,
      64
    ],
    "waves": 2,
    "last_level_waves": 3,
    "long_share": 0.25,
    "long_tokens": 3200,
    "short_tokens": 60,
    "max_tokens": 32,
    "rate_rps": 4.0,
    "rate_s": 60,
    "first_timeout_s": 300,
    "timeout_s": 120,
    "ready_timeout_s": 600,
    "variant_timeout_s": 480,
    "chars_per_token": 3.8
  },
  "sysctl": {
    "net/ipv4/ip_local_port_range": "ok",
    "net/ipv4/tcp_tw_reuse": "PermissionError: [Errno 1] Operation not permitted: '/proc/sys/net/ipv4/tcp_tw_reuse'"
  },
  "net_start": {
    "tcp": {
      "established": 1,
      "time_wait": 0,
      "close_wait": 0,
      "listen": 0,
      "syn_sent": 0,
      "total": 1
    },
    "ip_local_port_range": "1024 65535",
    "tcp_tw_reuse": null,
    "tcp_fin_timeout": null
  }
}
```

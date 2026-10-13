# vLLM PD debug matrix (plan pd-debug-vllm, note 19)

GPU link: peer access 0->1 True, GPU0->GPU1 copy 5.83 GB/s, CUDA IPC across processes True, packages {'nixl': '1.4.1', 'nixl-cu13': '1.4.1', 'nixl-cu12': '1.4.1', 'mooncake-transfer-engine-cuda13': '0.3.13.post1'}


| variant | verdict | ready_s | seq | c4 | c16 | c64 | rate4 | TTFT p50 c16 (s) | KV GB/s | expired | first error |
|---|---|---|---|---|---|---|---|---|---|---|---|
| push | no start | - | - | - | - | - | - | - | - | - | (APIServer pid=259) RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {} |
| pull | no start | - | - | - | - | - | - | - | - | - | (APIServer pid=583) RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {} |
| push-no-ipc | no start | - | - | - | - | - | - | - | - | - | (APIServer pid=907) RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {} |
| push-ipc-only | no start | - | - | - | - | - | - | - | - | - | (APIServer pid=1231) RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {} |
| mooncake-tcp | degrades | 272.9 | 3/3 | 8/8 | 32/32 | 3/64 | skip | 13.0587 | - | 0 | no tokens |
| push-host-buf | no start | - | - | - | - | - | - | - | - | - | (APIServer pid=2281) RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {} |
| pull-get-zcopy | no start | - | - | - | - | - | - | - | - | - | (APIServer pid=2605) RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {} |
| push-recompute | no start | - | - | - | - | - | - | - | - | - | (APIServer pid=2929) RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {} |
| push-lease120 | no start | - | - | - | - | - | - | - | - | - | (APIServer pid=3253) RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {} |


verdict: works · works (partial: deadline) · degrades (fails under load) · broken (sequential fails) · no kv path (smoke failed) · no start · not run. KV GB/s = vllm:nixl bytes / transfer seconds (NIXL only). Details: <variant>/result.json.

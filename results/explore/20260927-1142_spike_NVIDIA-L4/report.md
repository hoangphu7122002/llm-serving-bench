# Feasibility spike — NVIDIA L4

| case | result | ready | checks |
|---|---|---|---|
| base-0.6b | **OK** | 87.3 s | basic: ok (4.4 ms/tok); exact_len: ok |
| kv-fp8 | **OK** | 62.5 s | basic: ok (5.4 ms/tok) |
| weights-fp8-4b | **OK** | 79.5 s | basic: ok (20.8 ms/tok) |
| fp8-full-4b | **OK** | 65.4 s | basic: ok (21.0 ms/tok); long16k: ok |
| base-4b | **FAIL** | 71.6 s | basic: ok (32.6 ms/tok); exact_len: FAIL ; logprobs: ok; long16k: ok |
| lora-0.6b | **FAIL** | – s | y means the child failed. [2026-09-27 11:49:57] kill_process_tree called: parent_pid=6428, include_parent=True, pid=6428 |
| lora-4b-swap | **FAIL** | – s | y means the child failed. [2026-09-27 11:50:29] kill_process_tree called: parent_pid=6615, include_parent=True, pid=6615 |
| eagle3-4b | **FAIL** | – s | y means the child failed. [2026-09-27 11:51:03] kill_process_tree called: parent_pid=6812, include_parent=True, pid=6812 |
| ngram-0.6b | **OK** | 68.3 s | basic: ok (8.0 ms/tok) |
| chunked-512 | **OK** | 45.9 s | basic: ok (5.4 ms/tok); long16k: ok |
| prefix-report | **OK** | 48.0 s | basic: ok (5.4 ms/tok); metrics: ok |
| no-radix | **OK** | 47.8 s | basic: ok (5.4 ms/tok); metrics: ok |
| flashinfer-4b | **OK** | 133.3 s | basic: ok (32.5 ms/tok) |
| flashinfer-4b-rerun | **OK** | 61.5 s | basic: ok (32.5 ms/tok) |

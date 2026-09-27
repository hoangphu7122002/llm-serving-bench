# Feasibility spike — NVIDIA L4

| case | result | ready | checks |
|---|---|---|---|
| base-4b | **FAIL** | 62.7 s | basic: ok (32.6 ms/tok); exact_len: FAIL ; logprobs: ok; long16k: ok |
| lora-0.6b | **FAIL** | – s | means the child failed. [2026-09-27 12:24:50] kill_process_tree called: parent_pid=15301, include_parent=True, pid=15301 |
| lora-4b-swap | **FAIL** | – s | means the child failed. [2026-09-27 12:25:23] kill_process_tree called: parent_pid=15487, include_parent=True, pid=15487 |
| eagle3-4b | **FAIL** | – s | means the child failed. [2026-09-27 12:25:57] kill_process_tree called: parent_pid=15695, include_parent=True, pid=15695 |

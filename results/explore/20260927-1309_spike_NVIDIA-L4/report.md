# Feasibility spike — NVIDIA L4

| case | result | ready | checks |
|---|---|---|---|
| base-4b | **OK** | 266.0 s | basic: ok (31.2 ms/tok); exact_len: ok; logprobs: ok; long16k: ok |
| lora-0.6b | **OK** | 52.0 s | basic: ok (5.9 ms/tok) |
| lora-4b-swap | **OK** | 79.8 s | basic: ok (34.1 ms/tok); lora_all: ok |
| eagle3-4b | **FAIL** | – s | y means the child failed. [2026-09-27 13:17:08] kill_process_tree called: parent_pid=4577, include_parent=True, pid=4577 |

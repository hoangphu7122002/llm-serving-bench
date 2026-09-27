# 04 — verl, RL post-training, and why rollout is a serving problem

*2026-09-27 · reading, no GPU*

## What verl is
**verl** (`verl-project/verl`, a.k.a. **HybridFlow**, originally from ByteDance) is an open-source framework for
**RL post-training of LLMs** — the stage after pretraining/SFT where a model improves by trying tasks and being
rewarded (PPO, GRPO, DAPO, …). This is how recent reasoning/agent models (DeepSeek-R1-style, MiMo) are trained.

It orchestrates several roles on the same GPU cluster:
- **actor** (the policy being trained) — training engine FSDP / Megatron
- **rollout** — generates responses with an inference engine, **vLLM or SGLang**
- **reference / critic / reward** — scoring and regularization
- a controller that runs the loop, and weight resharding between training and generation layouts on the same GPUs.

![one RL step](img/verl-rl-loop.svg)

## The Xiaomi MiMo fork
https://github.com/XiaomiMiMo/verl — branch `mimo-oss`, on verl 0.9.0.dev. Reproduction code for the
*MiMo-V2.6: Scaling Reinforcement Learning Towards Self-Improvement* report:
- five **agentic** RL environments, each with its own verifier (the reward): software engineering (run tests),
  cybersecurity (reproduce vulnerabilities, rule checks), general knowledge (rubrics), web design (visual grading),
  music (symbolic composition, rules);
- `mimoagent` (fork of mini-swe-agent: harness, tools, sandboxes) and `uni-agent` (**model gateway** + trajectory capture).

## Why it matters for a serving project
The rollout phase is pure LLM inference and usually the largest share of an RL step. Its traffic is unusual:

| Property | Serving consequence | Our component |
|---|---|---|
| each prompt sampled *n* times (GRPO group) | *n* requests share one prompt → prefix/KV reuse | cache-aware routing (P3) |
| the step waits for the slowest sample | long-tail output lengths set the step time → **makespan**, not TTFT | length-aware scheduling (P5) |
| bursts of B×n requests, then idle | admission/queueing under bursts | admission policy |
| multi-turn agent episodes with tool latency | long, growing contexts; KV kept across turns | cache-aware routing, KV capacity (E5/E6) |

MiMo even puts a **model gateway** between agents and engines — the same architectural slot as our gateway.

## Can we apply it? — yes, as a workload, not as training
Running RL training is out of scope (needs many GPU-hours). But we can **simulate the rollout traffic**:

![rl-rollout on our gateway](img/rl-rollout-on-our-gateway.svg)

- Add a workload class **`rl-rollout`** to `src/workloads/`: B prompts × n samples (same prompt, temperature > 0),
  long-tail output lengths, sent as a burst; the next burst starts when all samples finish.
- New metric: **batch makespan** (+ prefix hit rate).
- Compare routing round-robin vs cache-aware, scheduling FCFS vs longest-first/SJF.
- Cost: one generator + one metric; runs inside the P3/P5 GPU sessions — no extra credits.
- Report angle: "a cache-aware gateway helps both user-facing serving and RL rollout."

Status: proposed, not yet in the roadmap (user to decide).

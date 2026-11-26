# 24 — Serverless GPU (Modal) and what it means for a serving endpoint (2026-10-14)

Why: the owner wants to build a serverless service of this kind later (job on demand, not a notebook). Sources are Modal's own docs and blog (marketing-heavy; cloud provider names and host topology are not public), plus what our runs showed.
Links: [GPU guide](https://modal.com/docs/guide/gpu), [preemption](https://modal.com/docs/guide/preemption), [truly serverless GPUs](https://modal.com/blog/truly-serverless-gpus).

## How the platform works (as documented)
- Capacity is pooled from several cloud providers. A shared buffer of idle, health-checked GPUs is sized by an optimizer (LP solver) from scraped prices, demand and supply; boot and weekly health checks (dcgmi).
- A function = a container started on demand and stopped when idle (billed per second). Containers run under gVisor (runsc + nvproxy for the GPU). State is not kept: it goes to a Volume or a remote store.
- Images load lazily (ImageFS, FUSE, content-addressed cache). CPU and GPU snapshots cut cold start: Modal quotes LLM replica start ~2000 s -> ~50 s; SGLang 84 s -> 17 s on a 1 GiB model. GPU snapshots are single-GPU only; multi-GPU NCCL can deadlock.
- `L4:n` = n GPUs always on the same machine; > 2 GPUs per container wait longer (we saw 4 x L4 queue 10-20 min, free while queued).
- All GPU functions are preemptible (no non-preemptible option for GPU). The container gets a graceful stop and restarts: work must be idempotent or checkpointed.
- Our 4 L4 showed bus IDs 80:00.0-80:03.0 and `nvidia-smi topo` failed: the host is probably a VM with passed-through GPUs. Not confirmed.

## Job on demand vs notebook
| | Notebook (Studio) | Job on demand (Modal) |
|---|---|---|
| Machine | one machine you hold | a container per call, gone after |
| Cost | while it runs, even idle | per second of container |
| State | in the machine | Volume / HF, lost otherwise |
| Failure | you see it at once | preemption, queue; resume must be coded |

This repo already works the second way: `modal run --detach`, plan steps with `.done` markers, resume after preemption (PR #120, verified live on 18l), results pushed to HF.

## Constraints for a real endpoint (users are waiting)
1. **Cold start.** A 4B model loads in ~3 min here; the 30B (31 GB) is slower (weights load at a few GB/s). Keep a warm replica (`min_containers`, costs money) or use snapshots (1 GPU only).
2. **Preemption while serving.** Router in front with retry, >= 2 replicas, stateless replicas. Our router (`src/gateway`) already returns 503 + Retry-After under admission control.
3. **GPU queue.** A 2-4 GPU container may wait 10-20 min: many 1-GPU replicas are easier to get than one TP server. Our best layouts are replicas (2 long + 2 short), so this fits.
4. **Autoscaling.** The benchmarks measure a steady load on a fixed number of replicas. Not measured: time to add a replica, behaviour on a sudden spike, cost of scale-to-zero. Needed before any claim about a serverless service.
5. **Cost.** Per-second billing helps only with low or bursty load; at steady high load the users-per-$/h table ([final-capacity-summary](../results/final-capacity-summary.md)) is what counts.

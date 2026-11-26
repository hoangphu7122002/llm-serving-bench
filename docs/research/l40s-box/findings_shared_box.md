# Findings: reliable GPU inference benchmarks on a shared box (2026-11-26)

Legend: [V] = verified in fetched page this session; [K] = from prior knowledge of NVML/nvidia-smi, verify with `nvidia-smi --help-query-gpu` on the box driver.
Budget note: 3 web searches + 4 fetches; two NVML/aicr URLs returned 404. Cross-platform parity (topic 4) has NO direct source found; rules there are engineering judgment.

## 1. Detecting an idle GPU

- [V] utilization.gpu = "Percent of time over the past sample period during which one or more kernels was executing on the GPU." Sample period 1/6 s to 1 s depending on product. https://man.archlinux.org/man/nvidia-smi.1.txt (driver 580 man page, 2025-26); same text at https://www.dell.com/support/kbdoc/en-in/000190243/na
- Why coarse: it is a time-fraction, not occupancy. One tiny kernel for the whole window = 100%; a kernel using 1 SM out of 142 = 100%. Zero = no kernel in window, NOT "nobody holds memory". Short bursty foreign jobs can fall between samples. [K, follows from definition]
- [V] utilization.memory = "Percent of time ... global (device) memory was being read or written." Same window.
- [V] memory.used = "Used size of FB memory." Includes contexts of any process (idle CUDA context ~300-500 MiB on recent GPUs [K]). Idle = tiny memory.used, not zero.
- [V] --query-compute-apps = "List of currently active compute processes"; PID field covers compute/graphics/other. Not supported on vGPU host. Fields [K]: pid,process_name,used_gpu_memory,gpu_uuid,gpu_bus_id.
- Container/PID-namespace caveat [K]: inside a container or without root, other users' PIDs may be hidden or show as empty. Foreign processes of other users usually still listed by pid on host, but not inside namespaces. Always cross-check memory.used vs sum(used_gpu_memory); gap = hidden foreign process.
- [V] Accounting mode: accounting.mode (Enabled/Disabled) "statistics are calculated for each compute process"; accounting.buffer_size = circular buffer size; query with `--query-accounted-apps=pid,gpu_utilization,mem_utilization,max_memory_usage,time` (not on vGPU host). Enabling needs root (`nvidia-smi -am 1`) [K]. Useful post-hoc: lists processes that ran and exited during our window, catching short foreign jobs that polling misses.
- Sampling tool [V]: `-lms N` = loop in ms; man page: min/max/avg also returned for power, utilization, clock display types. Prefer NVML Python (pynvml) directly: nvmlDeviceGetUtilizationRates, nvmlDeviceGetComputeRunningProcesses, nvmlDeviceGetProcessUtilization(since timestamp) [K].
- Query example: `nvidia-smi --query-gpu=index,uuid,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,clocks.sm,clocks.mem,temperature.gpu --format=csv,noheader,nounits -lms 500`
- Query example: `nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory --format=csv,noheader,nounits`

## 2. Detecting interference during a run

- Foreign PIDs: poll compute-apps; any pid not in our process tree on our GPU = interference. Also check other GPUs on NVLink/PCIe switch: [K] unrelated GPUs on same root complex / CPU socket contend for PCIe, host memory bw, CPU.
- [V] Clocks event reasons: "Retrieves information about factors that are reducing the frequency of clocks." NVML renamed throttle -> event reasons (old names deprecated). https://docs.nvidia.com/deploy/nvml-api/group__nvmlClocksEventReasons.html (listed by search; page fetch 404, content below [K])
- [K] nvidia-smi fields (new name / old name both exist on recent drivers): clocks_event_reasons.active | clocks_throttle_reasons.active; .gpu_idle; .applications_clocks_setting; .sw_power_cap; .hw_slowdown; .hw_thermal_slowdown; .hw_power_brake_slowdown; .sw_thermal_slowdown; .sync_boost; .supported.
- [K] NVML bitmask: 0x1 GpuIdle, 0x2 ApplicationsClocksSetting, 0x4 SwPowerCap, 0x8 HwSlowdown, 0x10 SyncBoost, 0x20 SwThermalSlowdown, 0x40 HwThermalSlowdown, 0x80 HwPowerBrakeSlowdown, 0x100 DisplayClockSetting. Under load, SwPowerCap (0x4) is normal for power-limited cards; HW slowdown (0x8/0x40/0x80) or SW thermal (0x20) are invalidating.
- [V] Power: man page "average power draw for the entire board for the last second, in watts" (averaged, not instantaneous). Field names [K]: power.draw, power.draw.average, power.draw.instant, power.limit, enforced.power.limit.
- [V] clocks.sm = "Current frequency of SM clock." Also clocks.max.sm, clocks.mem [K]. Record per-sample; sustained drop below baseline = throttling/contention.
- Variability evidence: PRISM (arXiv 2510.15596, 2025-10): microbenchmarks on V100/A100/H100/H200, 0.98-6.46% run-to-run variation on ONE GPU; ~76% of frequency changes due to software thermal limits. https://arxiv.org/pdf/2510.15596
- PAL (arXiv 2408.11919, 2024-08): compute-bound ResNet-50 geomean 22% variability across GPUs (max 3.5x); memory-bound far less; slow GPUs stay slow. https://arxiv.org/pdf/2408.11919
- Not All GPUs Are Created Equal (arXiv 2208.11035, 2022): manufacturing + thermal throttling in power-limited facilities. https://arxiv.org/pdf/2208.11035
- UMD Perlmutter/Frontier study (IPDPS 2026 draft, 2025-26): 2024-25 multi-month, 64-node jobs; network contention dominant; up to 1.4x (nanoGPT) and 3.2x (DeepCAM). https://pssg.cs.umd.edu/assets/papers/2026-05-variability-ipdps.pdf  (multi-node; single-node relevance is only "shared resources vary")
- NVIDIA AICR doc on inference perf fluctuation (H100 clusters): search summary says swings were traced to validator/gate, not hardware; page fetch 404, not verified. https://docs.nvidia.com/aicr/v0.22.0/contributor-guide/inference-perf-fluctuation-investigation.md

## 3. Validity rules from benchmark suites

- [V] MLPerf Inference rules (master, fetched 2026-11-26): https://raw.githubusercontent.com/mlcommons/inference_policies/master/inference_rules.adoc
  - Duration: SingleStream/Server/MultiStream "600 seconds"; Offline "1 query and 600 seconds". Min 600 s per performance run.
  - Offline: at least 24,576 samples per query.
  - Early-stopping suggested min queries: 24,576 (p90), 57,344 (p95), 90,112 (p97), 270,336 (p99). Quote: early stopping exists because few-query runs have higher variance.
  - Runs: 1 performance run per scenario + 1 accuracy run; fixed seeds (Mersenne Twister 19937), announced 4 weeks before deadline. So MLPerf does NOT repeat for variance; it relies on long duration + fixed seeds + replicability ("Results that cannot be replicated are not valid").
  - Warmup: rules document does NOT specify warmup (confirmed absent). LoadGen/implementations do warmup in practice [K].
  - Prohibited: detecting benchmark and altering behavior; hard-coding query count. Dataset unchanged at start of each run.
  - Note: MLPerf assumes exclusive SUT; no rule for foreign tenants. Shared-box rules below are ours.
- Earlier datacenter results page listed 60 s durations (older versions); current is 600 s. https://mlcommons.org/?p=396
- Other practice [K, no fetched source]: report median + p5/p95 or min/max across >=3 repeats; fix clocks (`nvidia-smi -lgc`) only if root and allowed (shared box: likely not); discard first N requests as warmup (vLLM/SGLang benchmark scripts commonly use warmup requests).

## 4. Cross-platform parity (cloud vs on-prem)

- No authoritative tolerance found in sources fetched. MLPerf requires the same reference model weights, fixed seeds, accuracy to target, and equal software across results within one context.
- Variability floor from evidence above: same-GPU run-to-run 1-6.5% (PRISM); cross-GPU same model up to 22% for compute-bound (PAL). So a parity tolerance tighter than ~5% on throughput is not supportable without many repeats; for different physical boards of the same SKU use wider.
- Pin and record on both platforms: GPU model + VBIOS/power limit (power.limit), driver + CUDA version, engine version/commit, model revision hash, dtype/quant, batch/concurrency, input/output length distribution, seed, ECC state, clocks.max.sm, PCIe gen/width (lspci / nvidia-smi pci.link.gen.current, pci.link.width.current).
- Parity metrics: correctness first (same outputs/accuracy within target on fixed prompts; greedy decode token-match rate), then throughput, TTFT p50/p99, TPOT p50/p99.

## Rules our code should enforce

Sampling
1. Poll NVML on ALL GPUs of the box every 500 ms (never slower than 1 s) from before warm-up to after the last request; log timestamp, util.gpu, util.mem, memory.used, power.draw, clocks.sm, temperature.gpu, clocks_event_reasons.active, compute-app list. Store the series with the run.
2. Enable accounting mode if permitted (`nvidia-smi -am 1`); after the run, query accounted apps for our GPUs over the window and fail on any foreign PID.

Pre-run idle gate (per target GPU)
3. Idle only if for 30 consecutive seconds (>=60 samples at 500 ms): util.gpu == 0 on every sample, util.mem == 0, compute-apps list empty, memory.used <= 1024 MiB (baseline recorded on empty box), clocks_event_reasons.active has no bits other than 0x1 (GpuIdle)/0x4.
4. If memory.used > sum(used_gpu_memory of listed apps) + 512 MiB, treat as hidden foreign process = busy.
5. Gate must pass again immediately before launching server (not minutes earlier); claim the GPU quickly via pinned CUDA_VISIBLE_DEVICES using UUID, not index.
6. Also require sibling GPUs on same PCIe switch / NUMA node: util.gpu < 10% mean over the same 30 s; host loadavg (1 min) < 50% of cores, else mark "host-contended" and do not run (or run flagged).

During-run interference (any one => invalidate run, mark `INVALID: interference`, auto re-queue)
7. Any foreign PID (not descendant of our launcher) on our GPU in any sample.
8. Any sample with clocks_event_reasons bits 0x8, 0x20, 0x40 or 0x80 set for >=2 consecutive samples (1 s). SwPowerCap 0x4 allowed but record fraction of time.
9. clocks.sm median in measured window < 90% of median in the first 60 s of the same run... or below baseline clocks.sm recorded on a calibration run by >10%; temperature.gpu >= 83 C (or driver slowdown temp minus 5 C).
10. Any sibling GPU (rule 6) util.gpu > 50% for >=10 s, or host CPU steal/loadavg > 80% of cores for >=10 s => flag; flagged runs reported separately, never in headline numbers.
11. Our own process must not be the cause: assert power.draw <= power.limit and no clocks_event bit 0x8 at idle before start.

Run protocol
12. Warm-up: discard first 60 s or first 50 requests (whichever is longer) and require clocks.sm and temperature to be stable (temperature slope < 1 C/10 s) before measured window starts.
13. Measured window >= 600 s (match MLPerf) AND >= 24,576 samples/requests for offline-style; shorter smoke runs labelled `smoke`, never published.
14. Repeat >= 3 valid runs per config with different seeds (fixed seed list recorded); report median and min-max. Spread (max-min)/median of throughput > 5% => run 2 more; still > 5% => mark `UNSTABLE`.
15. Run order: interleave configs (A,B,A,B) not A,A,B,B, so slow drift/ thermal state hits both equally.
16. Cooldown: wait until temperature.gpu within 5 C of idle baseline and util==0 before the next run.
17. On invalid run: discard its metrics but keep logs; retry up to 3 times, with exponential wait (2, 4, 8 min) for idle gate; then fail loudly (no silent shortened run).

Parity (cloud vs on-prem)
18. Record manifest (item list in section 4) and refuse comparison if GPU SKU, driver major, engine commit, model hash, dtype, or input dataset hash differ.
19. Correctness gate before perf: greedy output token-match >= 99% on a fixed 100-prompt set (or accuracy within the task target).
20. Declare parity if median throughput within 5% and TTFT/TPOT p50 within 10%, p99 within 20% across >=3 valid runs each; otherwise report as "not at parity" with the clocks/power/PCIe diffs. (Thresholds are our judgment, set from PRISM 1-6.5% same-GPU variance; tune after first measured spread.)

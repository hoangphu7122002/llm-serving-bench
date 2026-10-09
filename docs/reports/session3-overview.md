# GPU session #3 — overview (2026-10-08/09)

> Raw results: `results/runs/20261008-2029_session3_backends/report/report.md` · technical note: `docs/notes/06-gpu-session-3-assistant-mix.md`
> Symbols: **C** = requests in flight · **U** = users · **R** = response time · **Z** = think time
> · **TTFT** = time to first token · **TPOT** = time per output token after it · **att** = share of requests meeting the SLO

---

## 1. Timeline

```mermaid
gantt
    title Session 3 (Vietnam time)
    dateFormat YYYY-MM-DD HH:mm
    axisFormat %H:%M
    section Lightning 1×L4
    3a probe, OOM so it stopped   :crit, a1, 2026-10-08 18:45, 48m
    3b probe 5 variants           :b1, 2026-10-08 20:29, 62m
    winner + quality failed       :crit, b2, 2026-10-08 21:32, 2m
    capacity baseline             :b3, 2026-10-08 21:34, 50m
    capacity best fi-mixed        :b4, 2026-10-08 22:24, 45m
    validation U=214              :b5, 2026-10-08 23:09, 29m
    extension FP8 quality failed  :crit, b6, 2026-10-08 23:38, 3m
    section Modal
    setup + parity                :m1, 2026-10-08 23:03, 40m
    FP8 quality 2×L4              :m2, 2026-10-09 00:39, 12m
```

- **#3a**: died halfway
  - one variant (memfrac 0.85) ran out of GPU memory → the whole session stopped
- **#3b**: ran every step
  - the Studio stopped itself at 23:41
- **Modal**: first use
  - parity with Lightning + FP8 quality

---

## 2. Setup

```
 Model      Qwen3-4B-Instruct-2507 (bf16, 8 GB of weights)
 GPU        1 × L4 (24 GB, 300 GB/s memory bandwidth)
 Engine     SGLang 0.5.20
 Workload   assistant-mix (from the real traces, F3)
            ├─ chat 76.6 %   prompt ~630 tok  · answer ~46 tok · multi-turn
            ├─ rag  13.4 %   prompt ~3350 tok · answer ~15 tok · 1 turn
            └─ code 10 %     prompt ~1930 tok · answer ~8 tok  · 1 turn (assumption)
 SLO        strict   TTFT 0.5 s (rag/code 1 s) · TPOT 30 ms
            standard TTFT 1 s   (rag/code 2 s) · TPOT 50 ms
            relaxed  TTFT 2 s   (rag/code 4 s) · TPOT 100 ms
            pass = ≥ 90 % of requests within the limits
```

---

## 3. Measurement flow

```mermaid
flowchart LR
    P["02 probe<br/>5 variants × C 1/4/8/16<br/>Z = 0"] --> W["03 winner<br/>pick the best variant"]
    W --> Q["04 quality<br/>bf16 vs FP8"]
    W --> C["05 capacity<br/>C_max per tier"]
    Q -. FP8 ok? .-> C
    C --> L["Little's law<br/>C → U"]
    L --> V["06 validation<br/>U real users<br/>real Z"]
```

- **probe**: cheap, compares many variants quickly
- **capacity**: thorough, ≥ 300 requests per level
- **Little**: `U = C × (R + Z) / R`
  - mean Z = 351.5 s (from the traces)
- **validation**: run U users for real, check the prediction

---

## 4. Probe — changing the backend barely helps

```
 share of requests meeting the standard SLO, by C   (bar of 20 cells = 1.0 · │ = 0.9 threshold)

 C = 1
   triton-pytorch    █████████████████▋│  0.88
   flashinfer-mixed  ████████████████▊ │  0.84
   chunk512-mixed    ████████████████▊ │  0.84
   memfrac080        ████████████████▊ │  0.84
   eagle3            ██████████████████▎  0.91

 C = 4
   triton-pytorch    ████████████████▊ │  0.84
   flashinfer-mixed  █████████████████ │  0.85
   chunk512-mixed    ████████████████  │  0.80
   memfrac080        █████████████████▎│  0.86
   eagle3            ██████████▎       │  0.51

 C = 8
   triton-pytorch    █████████████▎    │  0.66
   flashinfer-mixed  ██████████████    │  0.70
   chunk512-mixed    ████████████      │  0.60
   memfrac080        ████████████▊     │  0.64
   eagle3            ████              │  0.20

 C = 16
   triton-pytorch    ████▋             │  0.23
   flashinfer-mixed  ██████▎           │  0.31
   chunk512-mixed    █████▊            │  0.29
   memfrac080        █████             │  0.25
   eagle3            █▋                │  0.08
```

| Variant | C=1 | C=4 | C=8 | C=16 | ITL p99 at C=16 |
|---|---|---|---|---|---|
| triton-pytorch (baseline) | 0.88 | 0.84 | 0.66 | 0.23 | 765 ms |
| **flashinfer-mixed** | 0.84 | 0.85 | **0.70** | **0.31** | 691 ms |
| chunk512-mixed | 0.84 | 0.80 | 0.60 | 0.29 | **162 ms** |
| memfrac080 | 0.84 | **0.86** | 0.64 | 0.25 | 713 ms |
| eagle3 | 0.91 | 0.51 | 0.20 | 0.08 | 834 ms |

- **No variant reaches 0.9** at C ≥ 4
- **TPOT at C=1 = 33.9 ms for all five** → the backend is not the bottleneck
  - the prediction "FlashInfer fixes TPOT" → **refuted**
- **eagle3 (speculative decoding)**: worst under load
  - the draft model competes for bandwidth and memory
- **chunk512**: much smoother tokens (ITL p99 162 ms vs ~700 ms)
  - but no gain in attainment
- ⚠ C=1 has only 24–44 requests → ±1 request = ±4 points (noise)

---

## 5. Why requests miss the SLO — TPOT, not TTFT

```
 C = 4, 209 requests (capacity baseline)
            TTFT met     TPOT met
 chat       97 %         80 %
 rag        97 %         77 %
 code       95 %         90 %
            ✓ fine        ✗ the culprit
```

```
 every decode step reads ALL the weights again
   8 GB ÷ 300 GB/s ≈ 27 ms   ← physical floor
   measured 34 ms at C=1

   0 ms        27   34        50 ms
   |───────────|────|─────────|
              floor actual   standard limit  → ~16 ms of headroom
         30 ms ← strict limit: BELOW the floor → bf16 can never meet it

 one rag/code request joins (prefill ~3000 tokens ≈ 0.5 s)
   → every request that is decoding has to wait
   → short answers spread that wait over few tokens → TPOT > 50 ms ✗
```

- **Bottleneck = memory bandwidth during decode**
  - not compute
  - not the attention kernel
- **Consequence**: to go faster, **read fewer bytes per step**
  - FP8: 8 → 4 GB
  - INT4: 8 → ~2 GB

---

## 6. Capacity — how many users?

```mermaid
flowchart LR
    A["C_max = 3<br/>(standard)"] -->|"R = 5.0–5.3 s<br/>Z = 351.5 s"| B["U ≈ 3 × (5 + 351) / 5<br/>≈ 200–214 users"]
```

| Variant | strict | standard | relaxed |
|---|---|---|---|
| baseline | 0 | C 3 → **~201** users | C 11 → ~471 |
| flashinfer-mixed | 0 | C 3 → **~214** users | C 12 → **~556** (+18 %) |

- **Small C, large U**
  - each user only "holds the GPU" ~5 s in every ~6 min
- **strict = 0**, as section 5 predicts
- C=1 measured properly (51 requests, 300 s): **0.96**
  - confirms the probe's C=1 (0.84) was noise

```
 baseline, standard attainment by C
 C   1    2    3    4    8    11   16
     0.96 0.95 0.92 0.79 0.53 0.36 0.18
     ████ ████ ███▊ ███  ██   █▍   ▋     ← the 0.9 threshold lies between C=3 and C=4
```

---

## 7. Validation — the prediction failed, because of how it was measured

```
 predicted (Little):  U = 214 → meets standard
 measured:            U = 214 → standard 0.42 ✗  relaxed 0.81 ✗
```

```mermaid
flowchart TD
    X["validation 0.42"] --> A["real load higher than expected<br/>0.92 req/s vs 0.60"]
    A --> B["think time NOT truncated<br/>mean 532 s, max 3.5 days<br/>traces: cut at 3600 s → 351 s"]
    A --> C["everyone started at once<br/>fast thinkers ask many times<br/>slow thinkers had not come back yet"]
    A --> D["C fluctuates a lot<br/>mean 6.1 · p90 11 · max 20"]
```

- **Little is not wrong** → the system **was not in steady state**
- **Fix (PR #31)**:
  - think time: lognormal(116, 1567) truncated at 3600 s
    - → median 104 · p90 1033 · mean 352 = matches the traces
  - users start "mid-think" (residual time)
  - validation measures exactly one level U
- **Real lesson**: even in steady state C fluctuates
  - → size U with **headroom** above the mean C

---

## 8. FP8 — quality

```mermaid
flowchart LR
    R["bf16<br/>GPU 0"] -- "200 prompts × 32 tokens" --> K{"compare<br/>top-5 logprobs"}
    F["FP8 weights + FP8 KV<br/>GPU 1"] --> K
    K --> O["KL 0.027<br/>top-1 agreement 95.4 %"]
```

- **Failed twice on Lightning** (two engines on one L4)
  - 1st: the eagle3 draft took the memory
  - 2nd: the bf16 engine took 11.2 GB first → no KV room for FP8
- **Worked on Modal 2×L4** (one engine per GPU)
- **Result**: ~5 in 100 first-choice tokens differ from bf16
- **The gate said "fail" — but the gate was wrong**
  - noise floor = the same engine asked twice → KL 0 → threshold ≈ 0
  - fix (PR #34): noise = bf16 vs bf16 with the other attention kernel
- **FP8 capacity**: not measured yet → session #4

---

## 9. Incidents & fixes

```mermaid
flowchart LR
    E1["memfrac 0.85 OOM<br/>(session 3a died)"] --> F1["probe skips a failed variant<br/>+ memfrac 0.80"]
    E2["eagle3 won on C=1 noise"] --> F2["PR 29 drop small levels"]
    E3["quality OOM ×2"] --> F3["PR 29 no eagle3<br/>PR 32 one GPU per engine"]
    E4["validation 0.42"] --> F4["PR 31 steady state"]
    E5["'hang' after validation"] --> F5["PR 31 one level only"]
    E6["noise floor = 0"] --> F6["PR 34 bf16 other kernel"]
```

| Incident | Effect | Fix |
|---|---|---|
| one variant OOM | lost session #3a | probe continues |
| small C=1 sample | wrong winner | #29 |
| 2 engines / 1 GPU | FP8 not measured | #29, #32 |
| untruncated Z + simultaneous start | wrong validation | #31 |
| search went on below U | looked like a hang | #31 |
| noise floor = 0 | FP8 failed the gate | #34 |
| Studio stopped before the copy | had to restart | lesson |

---

## 10. Modal — the second platform

```
                    Lightning L4     Modal L4      diff
 C=1 TPOT p50        33.9 ms          33.6 ms       -0.9 %
 C=4 TPOT p50        41.1 ms          41.1 ms        0 %
 C=4 tok/s           85.8             85.9           ≈ 0
 same: sglang 0.5.20 · torch 2.13 cu130 · flashinfer 0.6.18 · driver 580
```

- **Numbers from both platforms can be combined**
- **Rule**
  - 1×L4 → Lightning (0.79/h)
  - multi-GPU → Modal (2×L4 ~$1.9/h vs 2.37)
- **Modal**: $30/month, $0 when idle, spend limit $0 → the card is never charged

---

## 11. Cost

```mermaid
pie title Session 3 cost
    "3a Lightning (failed)" : 0.7
    "3b Lightning" : 2.6
    "Modal (setup + parity + FP8)" : 1.1
```

- Lightning: ~3.3 credits (~20 left)
- Modal: $1.1 / $30 (card $0)

---

## 12. Lessons

- **System**
  - L4 + 4B model: **decode is bandwidth-bound**
    - backend / kernel: almost no effect
    - speculative decoding: harmful under load
  - fewer bytes per step (FP8, INT4) = the main lever
  - long prefills cutting in = why TPOT jumps
    - small chunks / scheduler limits keep tokens steady
- **Measurement**
  - < 100 requests = noise
  - one failure must not kill the session
  - never two engines on one GPU
  - a comparison needs a sensible baseline (noise floor)
  - the generated workload must match the trace's **definition**, not only its median / p90
  - validation must be in steady state
  - Little gives the **mean**; the SLO is decided by the **tail** → keep headroom
  - read the logs before calling something a hang
  - copy results back before stopping the machine

---

## 13. Next

```mermaid
flowchart TD
    S3["Session 3 done<br/>bottleneck = bytes per step"] --> S4
    subgraph S4["Session 4 · Lightning 1×L4"]
      Q4["quality per class<br/>bf16 / FP8 / INT4 (held-out corpus)"]
      P4["probe bf16 / FP8 / INT4<br/>× chunk 256 · max-running · fcfs"]
      C4["capacity of the best<br/>+ steady-state validation"]
      F9["prefix cache + HiCache"]
      Q4 --> P4 --> C4 --> F9
    end
    S4 --> S5["Session 5 · Modal 2×L4<br/>replicas vs TP · PD · small MoE"]
    S5 --> S6["Session 6 vLLM / TRT<br/>+ multi-LoRA · embedding"] --> S7["Session 7 full PD + 3 models"] --> S8["Session 8 · 4×L4"] --> S9["Session 9 final tables"]
```

- **Prediction for #4** (`make predict`, C strict / standard / relaxed):
  - bf16 5 / 41 / 73
  - FP8 30 / 66 / 95
  - INT4 41 / 77 / 105
- **Question for #4**: how many users do quantization and caching add?
- **From #4 on**: answers saved per load level, greedy canary, all heavy outputs on the HF runs repo

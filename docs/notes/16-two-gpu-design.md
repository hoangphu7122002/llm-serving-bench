# 16 — Two L4: three layouts to compare (G3 design)

*2026-10-12 · **Status: plan, not run.** Plans `two-l4-replicas` (15a) / `two-l4-tp2` (15b) / `two-l4-length` (15c), code in
`src/gateway/` (replica router), `src/measure/adapters/replicas.py` (launcher), `cli/route.py`. Every expected result below is a
HYPOTHESIS until measured.*

## 1. Question and baseline

How many users do **two L4** serve at the SLO (standard / relaxed >= 0.90), and which layout is best? Model and engine stay the best
1xL4 config: Qwen3-4B-Instruct-2507 FP8 weights + FP8 KV, SGLang 0.5.20, chunked-prefill-size 256 (#4's winner + #4e, `VALIDATE_FROM`).

Baseline, one L4, 3 seeds (note 15): standard **fails at U 260** (0.886 +- 0.021, so the edge is a bit below 260); relaxed **holds at
260, fails at 560** (edge somewhere in between). Strict fails everywhere. "2x one L4" therefore means standard < 520 and relaxed
between 520 and 1120.

Hardware facts used (config/hardware.yaml): L4 = 24 GB, 300 GB/s, 242 TFLOPS FP8 peak; the two GPUs talk over **PCIe 4.0 x16, ~25 GB/s,
no NVLink**. Measured on L4 (note 12): prefill 0.197 ms/token at chunk 256 (17 % of FP8 peak); decode +7.8 ms fixed per step. Note 11:
on one L4 the standard misses are TTFT, mostly short requests stuck behind a 4-8k prompt prefill (~1-1.4 s): head-of-line.

## 2. The three layouts

```
 E2 replicas                 E3 tensor parallel 2            E4 length-aware replicas
 client ─► router (RR|LL)    client ─► SGLang --tp-size 2    client ─► router (length_aware)
            ├─► SGLang GPU0             GPU0 ◄─PCIe─► GPU1             ├─ >= 3000 tok ─► SGLang GPU0 ("long")
            └─► SGLang GPU1             (all-reduce x2 / layer)        └─ <  3000 tok ─► SGLang GPU1 ("short")
```

| | E2 replicas | E3 TP=2 | E4 length-aware |
|---|---|---|---|
| launched | 2 x `sglang.launch_server`, `CUDA_VISIBLE_DEVICES=0` / `=1`, own port each, + `python -m cli.route --policy round_robin` (plan param `VALIDATE_REPLICAS`) | 1 x `sglang.launch_server --tp-size 2 --enable-p2p-check` (`VALIDATE_ENGINE_ARGS`) | as E2 with `--policy length_aware --long-threshold-tokens 3000 --long-replicas 1` |
| measures | attainment per tier / class at U 400 / 520 / 640 / 800 / 1100, 3 seeds; router log (balance, router delay) | same levels; record step keeps `nvidia-smi topo -m` (PCIe / P2P) | same levels; router log shows the long / short split and each side's load |
| what it isolates | pure scale-out, no communication | one scheduler, double KV pool, halved prefill / weight reads, paid with PCIe all-reduces | head-of-line removal (note 11) at the cost of an uneven split |

The load generator is unchanged: it streams to the router URL (or the TP server) as it streams to one engine. Same plan mechanics as
`final-l4-*`: `VALIDATE_REPEATS` (levels ascending, 3 seeds each, 10-min windows, real think time), `deadline_guard`, report with
mean +- sd and the edge rule mean - sd >= 0.90.

## 3. Expectations by roofline (hypotheses)

**E2 replicas.** Round robin over a closed loop gives each replica ~U/2 users, so the first guess is exactly 2 x one L4: standard edge
just below 520, relaxed edge between 520 and 1120. Two effects move it:
- *lower*: round robin sends the next turn of a conversation to the other replica half the time; that replica has no cached prefix for
  it and prefills the whole history. Chat is 77 % of requests and multi-turn, so this costs real prefill (the policy `prefix_hash`
  keeps a conversation on one replica; available via `--env VALIDATE_REPLICAS=...`, not in the default plan).
- *higher*: least-loaded routing pools the two queues (one shared queue beats two separate ones in queueing theory); it should smooth
  the bursts note 11 found behind misses. Hypothesis: least_loaded >= round_robin; neither shortens any single prefill.

**E3 TP=2.** Per GPU, a decode step reads half the weights (4.0 GB FP8 → 2.0 GB per GPU: 13.4 → 6.7 ms at 300 GB/s) and half the KV,
and a prefill chunk does half the FLOPs. Paid with 2 all-reduces per layer per step (36 layers x 2 = 72; bf16 activations, tokens x
hidden 2560). Paper model (`predict/domain/capacity.py all_reduce_s`, 25 GB/s + an ASSUMED 15 us per call, `hardware.py`): 4.9 ms per
256-token prefill chunk, 1.3 ms per decode step at batch 16 (mostly the assumed per-call latency; the real PCIe latency on this host is
not known). Against that: a 256-token chunk costs ~50 ms on one L4 at the measured 0.197 ms/token, ~25 ms per GPU with TP 2. So TP 2
should cut the long-prompt TTFT that sets the standard edge on one L4 (note 11), by somewhat less than 2x. Paper model (`make predict ARGS="--model qwen3-4b-fp8 --kv-dtype fp8 --tp 2 --in-tok 2004 --out-tok 96
--think-s 351.5 --prefill-eff 0.169 --decode-overhead-ms 7.8"`): users TP 2 / one L4 = 3.3x strict, 2.3x standard, 2.2x relaxed.
That model is ~15x optimistic in absolute terms (no queueing, note 12); only the ratio is a hint. Hypothesis: E3 >= E2 on standard and
> **Correction (2026-11-01, Step 197):** "~15x" was against the single-run edge of 260. Against the three-seed edge of 225 the calibrated model (3,918 users) is 15 to 17 times too optimistic; the datasheet model is 17 to 24 times (report Ch4).
strict (shorter TTFT tail), E2 >= E3 on relaxed only if the all-reduce latency is much larger than assumed. Risk: without PCIe P2P in the
container, NCCL goes through host memory (slower, still correct); `--enable-p2p-check` makes SGLang test P2P instead of assuming it.

**E4 length-aware.** Long prefills never sit in front of short requests on the short replica, which is the main miss cause on one L4
(note 11 §A: 16-58 % misses with a long prefill pending vs ~2-3 % without). The split is uneven. Sampled from `assistant-mix`
(50k sessions, `sample_session`, history included):

```
 threshold (prompt tok)   share of requests   share of prompt tokens
 >= 2000                  46 %                78 %
 >= 3000                  29 %                60 %
 >= 4000                  18 %                43 %
```

At 3000 the long replica gets 29 % of requests but ~60 % of the prefill work, so it may saturate first; at 4000 the prefill split is closer
to even (the short side also carries most decode). Hypothesis: E4 beats E2 round robin on standard (short requests' TTFT), possibly above
2x one L4 (U 640 is the level that would show it); its long side (rag / code TTFT limit 2.0 s, long chat 1.0 s) is the risk. A
conversation that grows past the threshold moves once to the long replica and stays there, so E4 keeps most prefix-cache locality.
Token estimate: characters / 3.8 (corpus with the Qwen3 tokenizer: rag 3.65, chat 3.85, code 4.2 chars per token), no tokenizer in the
request path.

## 4. Router: what it is and what it costs

`src/gateway/domain.py` (pure): `Router` with policies `round_robin`, `least_loaded` (fewest in flight, ties rotate), `length_aware`
(threshold, long group = replicas 0..k-1, least loaded inside a group), `prefix_hash` (crc32 of the first message). `adapters.py`: stdlib
asyncio HTTP/1.1 server + httpx upstream (both already deps): forwards bytes as they arrive (chunked), counts in-flight around every
request (finally), 502 on an unreachable replica, `GET /health`, `GET /router/stats`, JSONL request log (`requests.router.jsonl`:
replica, estimated tokens, in-flight at pick, time to first upstream byte). Laptop check with the fake engine
(`tests/integration/gateway`): TTFT +1.8 ms median vs direct, TPOT unchanged; under U ~1000 on 8 CPU cores it is untested (risk below).

Alternatives not built: SGLang's own `--dp-size 2 --load-balance-method total_tokens|total_requests` (one server, internal DP; a cheap
extra comparison, engine args only) and `sgl-router` (Rust, cache-aware; not in the pinned venv).

## 5. Running it (needs the owner's go; nothing has been run)

```
 python scripts/vendors/modal/cli.py session --plan two-l4-replicas --session 15a --gpu L4:2 --hours 3.6
 python scripts/vendors/modal/cli.py session --plan two-l4-tp2      --session 15b --gpu L4:2 --hours 3.6
 python scripts/vendors/modal/cli.py session --plan two-l4-length   --session 15c --gpu L4:2 --hours 3.6
 cheaper screening pass (1 seed):  add --env 'VALIDATE_REPEATS={"levels": [400, 520, 640, 800, 1100], "seeds": [1]}'
```

```
 per plan            level-runs   GPU time   Modal cost (estimate, unverified: L4 ~$0.80/h per GPU, CPU $0.047/core/h, RAM $0.008/GB/h)
 3 seeds (default)   15           ~3.4 h     2 x L4 + 8 CPU + 32 GB = ~$2.2/h  →  ~$7.6
 1 seed (screen)      5           ~1.2 h     ~$2.7
 all three layouts                           ~$23 (3 seeds) · ~$8 (screen) · suggested: screen all 3 (~$8), then 3 seeds on the best (~$7.6)
```

Modal side: `--gpu L4:2` passes through `cli.py` → `app.py` (`gpu_run.with_options(gpu="L4:2", cpu=8, memory=32 GB)`, CPU / RAM scale
with the GPU count), `BENCH_GPU_COUNT=2` lands in `metadata.json`. The router runs in the bench venv (stdlib + httpx): **no image change**.
Before the first run: `make ci` + `make dry PLAN=two-l4-replicas SESSION_NO=15a` (done for this PR, all three plans), then optionally a
~1 min `python scripts/vendors/modal/cli.py check --gpu L4:2` (GPU, a few cents; shows `nvidia-smi topo -m`).

## 6. Risks

- Two SGLang servers + router + load generator on 8 cores: the report flags client lag p99 > 50 ms; the router log's `first_s` vs the
  client TTFT shows router delay.
- Both replicas load and JIT at once from one cache Volume (first start slower; ready timeout 15 min).
- TP 2: start-up slower (NCCL init, graphs on 2 GPUs); no P2P → slower all-reduce; a wrong answer under load shows in the canary.
- E4 threshold 3000 is a guess (user's value, note 11's "4k+"); it can be changed per run without code (`--env VALIDATE_REPLICAS=...`).
- Levels are placed from 1xL4 x 2; if a layout scales much better (E3 / E4), 1100 may still hold and the edge is not bracketed.

## 7. Later (not in these plans)

E5 prefill / decode disaggregation over PCIe (KV transfer at ~25 GB/s), E6 MoE spike (Qwen3-30B-A3B FP8, TP 2 / EP 2; roadmap G3),
E7 bigger dense models (8B / 14B) on 2 L4. Each needs its own design once E2-E4 are read.

## 8. Results (screen, 1 seed, 2026-10-12)

*Sessions 15a / 15b / 15c on Modal, 2 x L4 + 8 CPU + 32 GB, SGLang 0.5.20, FP8 weights + FP8 KV, chunked prefill 256, levels U 400 / 520 / 800 / 1100,
1 seed (seed 1), 10 min per level (`--hours 1.1` for 15a, `--hours 3.6` for 15b / 15c). Numbers copied from each run's
`validate/levels/rep1_U=*.json` (`attainment`) and `report/report.md`; light files in `results/runs/20261012-1058_session15a_two-l4-replicas`,
`results/runs/20261012-1115_session15b_two-l4-tp2`, `results/runs/20261012-1115_session15c_two-l4-length`. Heavy files are on HF (`push.log`).
The PD attempt 16a (`two-l4-pd`) failed in the KV transfer (see [note 18](18-pd-debug.md)); its rerun 16d (SGLang PD, Mooncake TCP with the
`tcp-fix` settings) is the last row of the table (`results/runs/20261012-2244_session16d_two-l4-pd`).*

Attainment = share of ALL requests inside the tier's SLO (definitions: note 15). With 1 seed there is no sd, so an edge is judged on the single value
(HOLDS at >= 0.90).

```
 layout                         tier       U=400   U=520   U=800   U=1100
 15a 2 replicas, round robin    strict     0.719   0.677   0.462   (none)
                                standard   0.895   0.921   0.828   (none)
                                relaxed    0.942   0.981   0.971   (none)
 15b one engine, TP=2           strict     0.606   0.621   0.284   0.000
                                standard   0.880   0.872   0.641   0.000
                                relaxed    0.929   0.984   0.881   0.000
 15c 2 replicas, length-aware   strict     0.722   0.724   0.502   0.257
   (>= 3000 tok -> replica 0)   standard   0.916   0.951   0.882   0.709
                                relaxed    0.946   0.994   0.977   0.844

 15d 15c again, seeds 1 / 2 / 3  strict     (only U=520 finished)  0.701 / 0.651 / 0.725
   (threshold 3000)             standard                          0.902 / 0.935 / 0.956  (mean 0.931)
                                relaxed                           0.956 / 0.988 / 0.999
 15e 15c with threshold 4000    strict     (not run)  0.587   0.345   (not run)
   (seed 1)                     standard              0.930   0.824
                                relaxed               0.985   0.973

 15f 15d rerun, seeds 1 / 2 / 3  U=640 / 800          640                 800
   (threshold 3000)             strict     0.630 / 0.577 / 0.690  0.539 / 0.500 / 0.600  (means 0.632 / 0.546)
                                standard   0.915 / 0.935 / 0.942  0.895 / 0.903 / 0.884  (means 0.931 / 0.894)
                                relaxed    0.985 / 0.994 / 0.995  0.980 / 0.987 / 0.976

 16d PD, 1 prefill GPU + 1 decode  strict     0.321   0.117   0.000   0.000
   (SGLang + Mooncake TCP, policy  standard   0.569   0.243   0.000   0.000
   pd, page 16)                    relaxed    0.779   0.393   0.000   0.000

 16e PD, as 16d + prefill chunk 2048  strict     0.460   0.360   0.000   0.000
   (prefill GPU only; decode chunk   standard   0.736   0.617   0.000   0.000
   256)                              relaxed    0.891   0.833   0.000   0.000

 1xL4 baseline (note 15, 3 seeds, mean +- sd)       U=260             U=560
                                strict             0.599 +- 0.009    0.186 +- 0.056
                                standard           0.886 +- 0.021    0.506 +- 0.149
                                relaxed            0.973 +- 0.020    0.804 +- 0.125
 1xL4 vLLM (U 320 / 615): standard 0.861 / 0.565, relaxed 0.961 / 0.802
```

Requests per level-run: 759-760 (U 400), 885-889 (520), 1311-1318 (800), 1581 (15b) / 1826 (15c) at 1100; 0 failed everywhere (15a-c).
16d: n = 757 / 875 / 995 / 1077 at U 400 / 520 / 800 / 1100 (fewer than 15a-c at 800 / 1100: requests failed late in the level).
15b U=1100: n = 1581, 0 failed, total_tps 237, yet attainment 0.000 in every tier: the engine answered but no request met even the relaxed SLO
(a collapse of latency, not an error).

### Reading

- **Length-aware (15c) is the best layout.** Standard holds at 400 and 520 (0.916, 0.951) and fails at 800 (0.882); that is more than 2x the 1xL4 standard
  edge (a bit below 260, where 0.886 +- 0.021 already fails). Relaxed holds through 800 (0.977) and fails at 1100 (0.844); on 1xL4 relaxed held at 260 and failed at 560.
- **Round robin (15a) is in between.** Standard holds at 520 (0.921) and fails at 800 (0.828); relaxed holds through 800 (0.971). Its U=1100 level is missing.
  Reason: `--hours 1.1` was too tight for the deadline guard (no time for the last level), and the end-of-run summary then crashed with
  `ZeroDivisionError` in `src/cli/run.py` (fixed by PR #94). 15b / 15c had `--hours 3.6` and finished.
- **TP=2 (15b) is the worst.** Standard fails at 400 and 520 (0.880, 0.872), relaxed holds only to 520 (0.984) and fails at 800 (0.881), everything is 0 at 1100.
  This fits the hypothesis of a slow PCIe all-reduce (no NVLink; section 6), but the run did not measure the all-reduce time, so the cause is not proven.
- **PD (16d) is far worse than every other layout** (standard 0.569 / 0.243 at 400 / 520 vs 0.895-0.951 for 15a-c; 0.000 at 800 and 1100). Measured
  from the replica logs and `requests.router.jsonl` (1 seed): the KV transfer is NOT the cause (router `first_s - prefill_s` ~ 0.03 s); the single
  prefill GPU queues (`prefill_s` p50 0.9-4 s at U 400-520, 85-315 s at U >= 800, 150-420 requests waiting); its speed peaks at ~5.5k tok/s against a
  mean load of 1.5-3.2k tok/s; the first 5 min had 40 simultaneous requests (`prefill_s` p50 8 s); the prefix-cache hit is 4.8 % (non-PD ~15 %) because
  policy `pd` is least-loaded, not sticky; the decode KV pool reached 0.79 with 72-77 `transfer-req` waiting near the end; from minute 45 on, 29-57 requests
  failed. Reading (inferred, not tested): one prefill GPU is the bottleneck, as note 17 expected; PD needs more prefill GPUs or sticky prefill
  (note 20) before it can compete. Detail: [note 18 section 7](18-pd-debug.md).
- **PD with prefill chunk 2048 (16e) is better than 16d but still far behind 15c.** Standard 0.736 / 0.617 / 0 / 0 (16d: 0.569 / 0.243 / 0 / 0; 15c: 0.916 /
  0.951 / 0.882 / 0.709). Failed requests dropped from 29-57 to 0-1 per level (n = 759 / 885 / 1153 / 1171). Reading (inferred, 1 seed): chunk 256 on the
  prefill GPU was part of the problem (it slows prefill and lets the queue grow); it is not the main cause, because the router log `prefill_s` still
  grows to minutes at U >= 800 (rough buckets of 600 s: p50 ~1 s early, 10 s, 54 s, 187 s late), i.e. one prefill GPU queues. Run: `results/runs/20261013-1823_session16e_two-l4-pd`
  (session id 16e, not 16a: the dir name was taken). PD stays dropped for 2 x L4.
- **Seed spread at U=520 is about +-0.03 (15d).** Standard 0.902 / 0.935 / 0.956 for seeds 1 / 2 / 3 (mean 0.931); strict 0.701 / 0.651 / 0.725. 15c's 0.951 was at the
  top of that spread; the real value is about 0.93, still >= 0.90, so the 15c edge reading holds. Seed 1 here (0.902) differs from 15c seed 1 (0.951) with the same
  settings: run-to-run noise, not only seed. Only U=520 finished: U=640 / 800 were lost (client call cancelled); the rerun is 15f. Requests n = 917 / 912 / 797,
  0 failed, client lag p99 14-26 ms. Run: `results/runs/20261013-2351_session15d_two-l4-length`.
- **Threshold 4000 (15e) is worse than 3000 (15c).** Standard 0.930 / 0.824 at U=520 / 800 (15c: 0.951 / 0.882), strict 0.587 / 0.345 (15c: 0.724 / 0.502). At 520 the standard
  gap (0.021) is inside the seed spread; strict (-0.14) and U=800 (-0.06, -0.16) are larger than it. Keep 3000. Reading (inferred): requests of 3000-4000 tokens
  stay on the short replica and lengthen its prefill stalls. 0 failed, lag p99 25 / 29 ms. Run: `results/runs/20261013-2351_session15e_two-l4-length`.
- **Length-aware standard edge with 3 seeds (15f, with 15d).** U=640: standard 0.915 / 0.935 / 0.942 (mean 0.931, sd 0.014), mean - sd = 0.917 >= 0.90, holds. U=800: 0.895 / 0.903 / 0.884
  (mean 0.894, sd 0.010), mean - sd = 0.884, fails. With 15d (U=520, mean 0.931) the 2xL4 length-aware standard edge is between 640 and 800; about 640 holds (3 seeds each).
  15c's 1-seed 0.882 at 800 is consistent. Relaxed holds at both (0.991 / 0.981). Strict never passes: 0.632 / 0.546 at 640 / 800 (0.55-0.73 across 15c-15f). n = 1034-1100 (640), 1267-1348 (800),
  1 failed request (U=640 seed 1), 0 elsewhere; client lag p99 10-16 ms. Standard at 640 equals 520 (0.931 both), so the standard curve is flat then drops by 800. Run: `results/runs/20261014-0200_session15f_two-l4-length`.
- **Strict is not reached by any layout** (best 0.724, 15c at 520), the same ceiling as on 1xL4 (note 15: long prompts alone cost >= 0.5 s of prefill on one L4).
- 400 < 520 in every layout is single-seed noise (2-5 points) plus one early client stall (below), not a real dip.

### What is NOT shown

- **1 seed.** Gaps under about 3-5 points are noise. 15c over 15a is within that at several levels (standard 0.916 vs 0.895 at 400, 0.951 vs 0.921 at 520); only
  800 (0.882 vs 0.828) and the missing 1100 separate them, and even that is one stream each. 15c over 15b is larger (0.951 vs 0.872 at 520, 0.882 vs 0.641 at 800).
- **No intermediate levels.** Edges are brackets: for 15c standard between 520 and 800, relaxed between 800 and 1100. 15a standard: 520-800; relaxed: > 800, unknown.
- 15a has no U=1100.
- Threshold 4000 was compared with 3000 (15e, 1 seed, 2 levels); no other thresholds. No `dp`-size comparison (SGLang's own data-parallel) was run; the long / short split of
  the request mix per level was not analysed here.
- **Client load.** The load generator ran on the same 8 cores as two engines and a router. Client lag p99: 16-59 ms (15c 43.6 ms at 800 and 58.8 ms at 1100, 15b 47.8 ms
  at 1100): near the CPU limit, so the 1100 levels may be pessimistic. Client lag max ~18-20 s at U=400 in all three runs (19.8 / 18.3 / 17.9 s) and 17.4 s at
  U=520 in 15a: one stall early in each session, 0.4-0.6 s at the other levels.
- Router delay (router log `first_s` vs client TTFT) was not read out here.

### Proposal (not decided)

3 seeds on the best layout (15c) at the edge brackets (e.g. U 520 / 640 / 800 for standard, 800 / 950 / 1100 for relaxed), a run with threshold 4000, and a
15a rerun with enough `--hours` for U=1100. Cost estimate in the compute log (Modal rates are estimates, unverified).


## 9. Four L4: layouts A-E (design, nothing run, 2026-10-13)

Why: on 2 x L4 length-aware routing is the best layout (§8), PD is bad (single prefill queue, notes 18 / 19), and the KV-reuse simulation (note 20) says
sticky routing by `prefix_hash` raises prefix-cache hits (4 x L4: round robin 14.1 % vs sticky 39.4 %). Modal `L4:4` = 4 GPUs in one container.
Same engine config as the 2 x L4 plans (SGLang, FP8 weights + FP8 KV, chunk 256, #4's winner), levels 800 / 1200 / 1600 / 2000, 1 seed, 10 min each.

```
 A four-l4-replicas        B four-l4-length                C four-l4-length-sticky           D / E four-l4-pd (optional)
 router (round_robin)      router (length_aware)           router (length_aware +            router (pd, prefill_sticky)
  ├─► GPU0                  ├─ >= 3000 tok ─► GPU0 (long)    within_group prefix_hash)        ├─ prefill GPU0, GPU1 ─┐ D = 2P + 2D
  ├─► GPU1                  └─ <  3000 tok ─► GPU1..3        ├─ >= 3000 ─► GPU0 (long)        └─ decode  GPU2, GPU3 ◄┘ E = 3P + 1D
  ├─► GPU2                       (least loaded)             └─ <  3000 ─► GPU1..3 by
  └─► GPU3                                                       conversation key (margin 4)
```

| Layout | Plan (session) | What it measures | Hypothesis |
|---|---|---|---|
| A replicas, round robin | `four-l4-replicas` (18a) | scaling of 4 plain replicas; the baseline | ~2x the 2 x L4 edge; low prefix reuse (3 of 4 turns land on a replica without the prefix) |
| B length-aware 1 + 3 | `four-l4-length` (18b) | the length split with a 3-replica short group | beats A on short-request TTFT (no head-of-line behind long prefills); the single long replica (1 GPU, ~60 % of prompt tokens) may saturate first |
| C B + sticky in the group | `four-l4-length-sticky` (18c) | B vs C isolates stickiness (prefix hits, TTFT, users at SLO) | prefix hits well above B (simulation: 14 % -> 39 % for the short group); gain only if hit share turns into saved prefill; hot-key imbalance is bounded by the margin |
| D PD 2P + 2D, E PD 3P + 1D | `four-l4-pd` (17) | does PD pay when the prefill side has several GPUs + sticky prefill | optional: 2 x L4 PD failed on the single prefill queue (not on KV transfer, ~0.03 s); expect it behind B / C unless the prefill queue is the only fix needed |

Router change (PR `feat/four-l4-layouts`): policy `length_aware` takes `within_group: "least_loaded"` (default, unchanged) or `"prefix_hash"` (needs n >= 3;
`within_group_margin`, default 4). Inside a group of >= 2 replicas the replica is `prefix_key % group size`, least loaded when it has more than the margin
in-flight requests above the least loaded of the group. `long_replicas: k` sets the group sizes (default 1; `2` = 2 long + 2 short, not planned yet).
The router stats / log report `group_fallbacks`. Unit tests: 1 + 3 and 2 + 2 groups, fallback, spec checks.

Read for the report: standard / relaxed attainment per level (A vs B vs C), per-replica load from `requests.router.jsonl`, `group_fallbacks`, prefix-cache hit
share per replica (engine logs), client lag (8 CPU cores serve 4 engines + router + load generator: p99 > 50 ms means the high levels are pessimistic).

Cost (estimate, Modal L4:4 ~ $4.4/h is a guess, UNVERIFIED): each of A / B / C ~1.1 h ~ $4.8 (cap 1.8 h ~ $7.9); the three ~ $14.5; D / E ~ $5.3 each (1.2 h).
A vLLM engine variant of the best layout is a possible later plan (not written); PD on vLLM is not run (owner decision, note 19).

### 9.1 Decisions for the 4 x L4 runs (grilled with the owner, 2026-10-14)

- B (`four-l4-length`, 18b) and C (`four-l4-length-sticky`, 18c): capacity search, coarse steps (`start` 800, `rel_tol` 0.25, standard tier only), not fixed levels. Cap 1.2 h each.
- A (replicas) is dropped; at most one level later, at the winner's edge (~$1), for a same-U comparison.
- B vs C: a gap of 0.05 or more in standard attainment at the same U decides; a smaller gap -> 3 seeds for both at one level (1 seed spread on 2 x L4 was about +-0.03, 15d).
- 2 long + 2 short is run only if B shows replica 0 saturated while replicas 1-3 are idle (`requests.router.jsonl`).
- Load generator stays in the container (same as all earlier runs). Client lag p99 > 50 ms -> stop, build a multi-process generator first.
- D (PD 2P + 2D only, `four-l4-pd`; 3P + 1D is not run): same coarse search as B / C, prefill chunk 2048 (decode 256; 16e showed a bigger chunk helps), last, ~$3-4; the aim is a number for "does PD pay on L4 / PCIe".
- Each step is a separate run, started only when the owner says so; account: backup ($30).

### 9.2 Admission control on top of B (design, nothing run, 2026-10-14)

Plan `four-l4-length-admit` (18d, draft): B (length-aware 1 + 3) with a cap on the requests in flight of each group (`admit: {"max_in_flight_long": N,
"max_in_flight_short": M, "retry_after_s": S}` in VALIDATE_REPLICAS; absent = off, every earlier plan unchanged). Over the cap the router answers
**503 + Retry-After** without calling an engine (in-flight counts untouched), logs the request with status 503 in `requests.router.jsonl` and counts it
in `/router/stats` `rejected`. A rejected user waits Retry-After, then starts a new session (`measure/domain/users.py`; before, a failed turn restarted
at once, a tight retry loop). Priority scheduling was dropped (owner, 2026-10-14).

```
 request ─► length_aware pick ─► group (long: GPU0 · short: GPU1..3) in flight >= cap? ─ yes ─► 503 Retry-After (FAILED in attainment)
                                                                                      └ no ──► engine (as B)
```

- **Hypothesis:** past the edge the queue, not the GPUs, makes TTFT / TPOT miss the SLO for *every* request; refusing the excess keeps the admitted ones
  inside it. At **1.5 x B's edge**, attainment with rejects counted as failed is **>= B + 0.05** and does not collapse; at **B's edge** it loses **no more
  than 0.03** against B. **DROP** admission control otherwise.
- **Measured honestly:** a rejected request stays in the denominator and is a FAILED request (`metrics.meets`: status "503" never meets an SLO).
  `reject_rate` (and `n_rejected`) are in every level file, the load summary and the report next to attainment, always. The attainment of the admitted
  requests alone is never reported as pass / fail. Compare **TPOT p99** too (a cap should lower it; if not, the cap is not where the queue is).
- **No tuning on the evaluation seeds:** the caps are fixed from **B's router log** (in-flight per group at B's edge, where B still passed) BEFORE the run.
  The plan's caps are 0 placeholders that fail validation until set; levels [edge, 1.5 x edge] are placeholders 1200 / 1800 until B's edge is known.
  The baseline is B at the same levels and seeds (paired), 3 seeds each.
- **Risks:** caps too low reject servable requests (the edge check catches it); a short Retry-After (default 3 s, owner 3-4 s) turns rejected users into extra requests (n and
  reject_rate grow: conservative for admission control); a rejected session is replaced by a newly sampled one (class mix drift: read per-class attainment).

### 9.3 First 4 x L4 result (smoke 18s, layout B at U=800, 1 seed, 2026-10-14) and the screening strategy

- 4 x L4 in one container started (backup account; first try queued ~20 min for 4 GPUs, no cost while queued). 4 SGLang replicas + router fine, 0 failed, client lag p99 32.7 ms (< 50 ms: no multi-process load generator needed). Cost ~$1.3 (validate 901 s).
- B at U=800: strict 0.758, **standard 0.883**, relaxed 0.954, n 1355. On 2 x L4 (15c) standard at U=800 was 0.882 (15f, 3 seeds: 0.894 +- 0.009): **no gain from 4 GPUs on standard**; strict is much better (0.50 -> 0.76).
- Cause: the single long replica saturates (router log, TTFT per replica, router-side first byte):

| replica | requests | TTFT p50 | p90 | TTFT <= 1 s | in flight (mean / max) |
|---|---|---|---|---|---|
| 0 (long, >= 3000 tokens) | 328 | 1.45 s | 16.5 s | 32 % | 3.8 / 23 |
| 1 (short) | 386 | 0.18 s | 0.55 s | 94 % | 1.6 / 19 |
| 2 (short) | 362 | 0.22 s | 0.66 s | 94 % | 1.6 / 19 |
| 3 (short) | 362 | 0.25 s | 0.64 s | 93 % | 1.7 / 19 |

- Strategy (owner, 2026-10-14): screen cheaply, search only the winner. Each variant = 1 level (U=800), 1 seed, cap 0.5 h (~$1.3); compare with B (0.883); a variant gets a capacity search (~$4) only if standard >= 0.93 (B + 0.05; 1-seed spread is about +-0.03). Variants: `four-l4-length-2x2` (2 long + 2 short, 18e), `four-l4-length-sticky` (C, 18c), `four-l4-pd` (2P+2D, prefill chunk 2048, 18-PD), `four-l4-length-t4k` (threshold 4000 with 1 + 3, 18f; worse on 2 x L4 because the short group was one GPU, now it has 3 idle GPUs). Dropped by the owner: A (4 plain replicas), vLLM, priority, speculative decoding. If no variant reaches 0.93: spillover (long requests overflow to idle short replicas; needs router code). Then, on the winner: 3 seeds if two variants are close, `--enable-mixed-chunk`, admission control (cap of the long group from the log above). Screen command: `--env 'VALIDATE_SEARCH={"start": 800, "max_users": 800, "rel_tol": 0.25, "tiers": ["standard"]}'`.

### 9.4 Multi-process load generator (`VALIDATE_WORKERS`, 2026-10-14; code only, not run on a GPU)

- **Why.** The load generator is one asyncio process: one core. On 4 x L4 one container runs 4 SGLang engines + the router + the
  generator on 8-16 cores. Client lag p99 (how late the generator's event loop wakes up) was 32.7 ms in 18s and 42.6 ms in 18e at U=800;
  it grows with U and will pass the 50 ms gate at U >= 1200. Then requests wait in the client, not in the engine, and TTFT / TPOT look
  worse than the engine is: the result is pessimistic. Owner's decision (§9.1): keep the generator in the same container (comparable with
  every earlier run) but split it over several processes.
- **How.** `search.workers: K` in the experiment (plan param `VALIDATE_WORKERS=K`, `--env 'VALIDATE_WORKERS=4'`; `scripts/plan_steps.py`
  `build_validation(workers=)`, `scripts/steps/validate.sh`, the dry run uses the same path). `cli.run` then spawns K processes
  (`measure/adapters/workers.py`, multiprocessing spawn): user i runs in process i % K. Every user keeps its own random stream
  (seed x 1 000 003 + i) and its own start delay (stationary start: drawn once for all U users), so **K = 1 and K = 4 send exactly the same
  users, turns, prompts and think times**; only the process that sends them changes (unit test: digest of every user's sends and waits on
  the real mix, recorded on main before the change, equal for K = 1, 2, 4). All workers start at one shared instant (perf_counter is
  system-wide monotonic); the parent ends the window with the same rule as before (warm-up, `measure_s` 600 s, extended by
  `min_requests`) over the counts of ALL workers, and every worker uses the same window bounds. The parent merges every record: n,
  n_failed, attainment, total_tps, window_s, answers, client lag p99 / max (pooled over all workers' samples), and runs the canary and the
  GPU sampler once (not per worker).
- **Failure is loud.** A worker that raises or dies fails the level (`WorkerFailed`, no level file written: users are never silently
  missing). `timeout --signal=INT` (the session wrapper) signals the whole process group: workers ignore SIGINT, the parent stops them
  (stop event, then terminate); SIGTERM / deadline stop does the same; a worker whose parent is gone exits.
- **Default off.** Without `VALIDATE_WORKERS` (or K = 1) the old single-process code path runs unchanged: same level files, no
  `workers` key in `levels/*.json` (absent = 1). With K > 1 the level json has `"workers": K`; `metadata.json` always has `workers`.
- **Comparability.** K > 1 results compare directly with earlier runs: the same users are drawn, only the client is faster. Earlier
  single-process levels with high client lag (p99 tens of ms, e.g. 18s / 18e at U=800) are slightly pessimistic; below ~10 ms the
  difference is noise.
- **How many workers.** Each SGLang engine keeps ~2-3 busy processes (scheduler busy loop + tokenizer / detokenizer), the router one
  core. With 16 CPUs on L4:4: about 4 x 2.5 + 1 = 11 cores busy, so **K = 4** (one core each) fits; with 8 CPUs K = 2. More workers than
  free cores only move the lag from the generator into the engines. Read `client_lag_p99_ms` per level: it should drop to a few ms.
- **Not covered.** The router (`cli.route`) is still one asyncio process; its delay is in `requests.router.jsonl`, not in client lag.


### 9.5 Result: 4 x L4 layout 2 long + 2 short (18e, 18g, 18h; 1 seed; 2026-10-14)

- Setup: 4 x L4 in one Modal container (backup account), SGLang (qwen3-4b-fp8, fp8 KV, chunked prefill 256), `length_aware` router, threshold 3000 tokens,
  **2 long replicas (GPUs 0, 1) + 2 short (GPUs 2, 3)**. 1 seed. 18e: U=800, single-process generator. 18g: U=1200, `VALIDATE_WORKERS=4`.
  18h: capacity search from 1200 (known from 18g, not re-run), levels 1500 / 1800 / 2400, `VALIDATE_WORKERS=4`.
  Runs: `results/runs/20261014-1235_session18e_four-l4-length-2x2`, `20261014-1420_session18g_...`, `20261014-1442_session18h_...`.

| U | strict | standard | relaxed | n | client lag p99 | failed | workers |
|---|---|---|---|---|---|---|---|
| 800 (18e) | 0.770 | **0.956** | 0.990 | 1355 | 42.6 ms | 1 | 1 |
| 1200 (18g) | 0.668 | **0.925** | 0.970 | 2037 | 5.2 ms | 0 | 4 |
| 1500 (18h) | 0.514 | **0.838** | 0.925 | 2627 | 14.3 ms | 0 | 4 |
| 1800 (18h) | 0.406 | **0.844** | 0.930 | 3103 | 16.1 ms | 0 | 4 |
| 2400 (18h) | 0.191 | **0.636** | 0.787 | 4072 | 30.4 ms | 1 | 4 |

- Search (standard, rel_tol 0.25): pass 1200 (reused from 18g) / fail 1500 (gap 25% = rel_tol), stop. Edge bracket 1200-1500.
- Comparison at U=800, standard: layout B (18s, 1 long + 3 short) 0.883, strict 0.758, relaxed 0.954; **2+2 (18e) 0.956**, strict 0.770, relaxed 0.990.
  2 x L4 length-aware (15f, 3 seeds): holds at 640 (0.931), fails at 800 (0.894).

Per-replica TTFT (router-side first byte, `requests.router.jsonl`, status 200, whole run incl. warm-up and canary; file not committed):

| run | replica | requests | TTFT p50 | p90 | p99 |
|---|---|---|---|---|---|
| 18e (U=800) | 0 long | 189 | 0.93 s | 1.79 s | 7.0 s |
| 18e | 1 long | 140 | 0.84 s | 1.84 s | 5.6 s |
| 18e | 2 short | 558 | 0.24 s | 0.70 s | 4.4 s |
| 18e | 3 short | 550 | 0.22 s | 0.64 s | 5.5 s |
| 18g (U=1200) | 0 long | 257 | 1.10 s | 2.65 s | 11.7 s |
| 18g | 1 long | 236 | 1.09 s | 3.13 s | 12.0 s |
| 18g | 2 short | 821 | 0.25 s | 0.69 s | 2.0 s |
| 18g | 3 short | 802 | 0.27 s | 0.72 s | 3.0 s |

Reading:
- Second long replica fixes B's problem: long replica p90 TTFT 16.5 s (B, 18s) -> 1.8 s (2+2, 18e). Standard at 800: 0.883 -> 0.956.
- **Standard edge on 4 x L4 2+2 is about 1200-1500**, about 1.9-2.3x the 2 x L4 edge (640-800): near-linear scaling. Caveat: 1 seed; 0.925 at 1200
  is within the +-0.03 seed spread of the 0.90 line, so 1200 is not yet confirmed: 3 seeds at 1200 (and at 1500) are still needed.
- Strict never passes (0.51 at 1500, 0.67 at 1200): the long-prompt ceiling (long prompts alone miss the strict TTFT), same as on 2 x L4.
- Standard is not monotonic in U (1500 0.838, 1800 0.844): noise at 1 seed, not a trend. Relaxed holds up to 1800 (0.930); fails at 2400 (0.787).
- 18e (single process, lag p99 42.6 ms) is slightly pessimistic versus 4-worker levels; lag stays <= 30 ms up to U=2400 with 4 workers.
- Quality: valid 99.1-100 % per class at 1500-2400, repetitive <= 0.8 %.
- Cost (backup account): 18e ~$1.1 (validate 812 s), 18g ~$1.25 (825 s), 18h ~$2.8 (validate 2139 s). Two earlier 18e attempts failed for
  infrastructure reasons (validate skipped for time; laptop disconnect without `--detach`; Modal preemption): ~$2.6 lost.

### 9.6 Results: screens at U=1500 (sticky 18i, threshold 4000 18j, PD 2P+2D 18k) and 3 seeds at U=1200 (18g + 18m); 2026-10-14

- Setup: same 4 x L4 container, SGLang (fp8 + fp8 KV, chunk 256), `VALIDATE_WORKERS=4`, backup account. Screens: 1 seed at U=1500, compared with 2+2 least-loaded (18h: standard 0.838).
  18i = 2 long + 2 short, `within_group prefix_hash` in the short group. 18j = 2+2, threshold 4000. 18k = PD 2 prefill + 2 decode (prefill chunk 2048).
  18i and 18k used `VALIDATE_SEARCH` with start = max = 1500: the failing level made the search probe U=1 (empty level, 0.0; ~10 min lost each). Later screens use `VALIDATE_REPEATS`.
  Runs: `results/runs/20261014-1549_session18i_...`, `18k_...`, `20261014-1621_session18j_...`, `20261014-1800_session18m_...`.

| Variant (U=1500, 1 seed) | strict | standard | relaxed | n | lag p99 |
|---|---|---|---|---|---|
| 2+2 least-loaded (18h) | 0.514 | **0.838** | 0.925 | 2627 | 14.3 ms |
| 2+2 sticky prefix_hash (18i) | 0.527 | **0.834** | 0.925 | 2631 | 14.2 ms |
| 2+2 threshold 4000 (18j) | 0.361 | **0.845** | 0.946 | 2505 | 15.7 ms |
| PD 2P+2D (18k) | 0.000 | **0.000** | 0.001 | 2629 | 21.8 ms |

- Winner rule (gap >= 0.05 decides): sticky (-0.004) and threshold 4000 (+0.007) are inside the 1-seed spread of 2+2 least-loaded: **no gain, keep 2+2 / 3000 / least-loaded.**
  Threshold 4000 hurts strict (0.361 vs 0.514): more long-ish prompts land on the short replicas.
- PD collapses at 1500 (standard 0.000): the 2 prefill replicas queue everything (single prefill queue, as on 2 x L4); not a KV-transfer cost.
  PD was not tried at U=800 (proposed, not approved).

3 seeds for 2+2 at U=1200 (seed 1 = 18g, seeds 2 and 3 = 18m; `VALIDATE_REPEATS`):

| tier | seed 1 | seed 2 | seed 3 | mean ± sd | mean - sd | edge |
|---|---|---|---|---|---|---|
| strict | 0.668 | 0.638 | 0.702 | 0.669 ± 0.032 | 0.637 | fails |
| standard | 0.925 | 0.918 | 0.929 | **0.924 ± 0.006** | 0.918 | **holds** |
| relaxed | 0.970 | 0.974 | 0.978 | 0.974 ± 0.004 | 0.970 | holds |

- Per class (seeds 2, 3), standard: chat 0.925, rag 0.898, code 0.949 (rag is the class closest to the line). Lag p99 5.8-11.5 ms.
- **4 x L4 standard edge (2 long + 2 short): holds at 1200 (3 seeds), fails at 1500 (0.838, 1 seed)** = 1.9x the 2 x L4 edge (640). Strict stays under its ceiling (~0.71).
- Resume after preemption verified on a real preemption (18l): "RESUMED after preemption (restart 1)", record skipped, but only 28 min of the 1.0 h cap were left, so validate was skipped for time. Rerun as 18m with `--hours 1.5`.
- Cost (backup, estimate): 18i ~$1.9, 18k ~$2.0, 18j ~$1.1, 18l ~$1.0 (preempted, no result), 18m ~$1.8.


### 9.7 Result: admission control at U=1500 (18n); 2026-10-14

- Setup: 2 long + 2 short, threshold 3000, least-loaded, caps long 12 / short 16 (in flight, summed over the group), 503 + Retry-After 3 s; U=1500, seed 1, `VALIDATE_REPEATS`. Run `results/runs/20261014-1930_session18n_...`.

| U=1500, 1 seed | strict | standard | relaxed | rejected | lag p99 |
|---|---|---|---|---|---|
| 2+2 least-loaded (18h) | 0.514 | **0.838** | 0.925 | 0 | 14.3 ms |
| 2+2 + admit 12/16 (18n) | 0.459 | **0.751** | 0.821 | 14.9% (458 of 3069) | 23.1 ms |

- Rule was >= 0.888 to be worth 3 seeds: **0.751, below even the baseline. Admission control dropped.** Rejected requests count as failed; the admitted ones are not served fast enough to make up for them.
- Cost (backup, estimate): 18n ~$1.0 (validate 14 min).

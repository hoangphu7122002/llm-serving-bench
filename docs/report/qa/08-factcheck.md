# Fact-check: docs/report/chapters/08-serving-system.tex

Checked against the repo, not copied from the draft. "Nxx" = docs/notes/xx, "CL n" = CHANGELOG step n, "SIM" = docs/results/autoscale-sim.md and a rerun of `scripts/analysis/autoscale_sim.py` (offline, stdlib), "CAP" = docs/results/final-capacity-summary.md, "EP" = `src/serve/` code and `configs/serve/` (read only), "CH1/CH6" = chapters 1 and 6.

## Numbers and claims

| # | claim (short) | value in text | source | verdict |
|---|---|---|---|---|
| 1 | checks ran on bf16 pool, 8 slots, Triton backend | bf16, Triton attention, PyTorch sampler | CL 151, 152 ("bf16, Triton backend, 8 slots"); EP `src/ops/serve/modal/pool.py` (model dir `qwen3-4b-instruct-2507` = bf16 key in `configs/models.yaml`, flags `--attention-backend triton --sampling-backend pytorch`, no quant flag); `configs/engines/sglang-default.yaml` | ok (writer's inference confirmed). Note: pool.py hard-codes the flags, it does not read the YAML |
| 2 | strict never passes, 0.60 at 260, ceiling ~0.71 | | CAP | ok |
| 3 | edges 225 / 640 / 1,200, third GPU not measured | | CAP; CH1 | ok |
| 4 | 29 % of requests >= 3,000 tokens carry ~60 % of prompt tokens | | CH6 (N16 §3) | ok |
| 5 | admission control 0.751 (14.9 % refused) vs 0.838 | | N16 §9.7 (458 of 3,069) | ok |
| 6 | Modal S2 in region: TTFT p50 0.69 -> 10.1 s, 11 / 15 containers, 7 of 2,420 failed | | N36 §1 | ok |
| 7 | cold start 220-270 s SGLang, 270-420 s vLLM; parts 90-185 / 41-55 / 74-108 s; weights 1-6, graphs 32-64 s | | N32 §1 | ok |
| 8 | embedding 0.08 calls/s at 225 users; 51 M tokens for 10,000 files | | N26, N29 | ok |
| 9 | design history: note 30 fixed fleet K, note 33 LiteLLM/Redis/SQS/alerts | "differs from note 33 in one respect" | N30, N33; EP has no LiteLLM, no Postgres, plus a DynamoDB variant | **fixed** ("departs in three places") |
| 10 | "With DynamoDB the gateway waits T = 0 and refuses at once" | | EP `configs/serve/serverless/gateway.yaml` (T = 0, no cold wait); `src/ops/serve/aws/terraform/configs/gateway.yaml.tftpl` (T = 0 **and** `cold_start_timeout_s: 90`, commit 32f61ae 2026-10-21); `core/gateway/service.py` (empty pool waits cold_start); `adapters/dynamo_admission.py` (refusal counted on first failed acquire, then polls) | **fixed**: full pool refused at once; empty pool on AWS template waits up to 90 s; added after the AWS apply, so never run there (text in §8.1 and "Scale to zero") |
| 11 | gateway status codes 401/404/429/503/502; frames | | EP `core/gateway/service.py`, `relay.py`, `frames.py` | ok |
| 12 | router chars/3.5, >= 3,000 -> long, images ignored; 10,500 -> 3,000, 10,400 -> 2,971 | | EP `core/routing/router.py`, `configs/serve/example.yaml` | ok |
| 13 | Ch6 router 3.8 chars/token | | CH6 §6.1 | ok |
| 14 | fair share: 60 s window, pie 600, borrow, weighted share among active, 3x cap, 429 + Retry-After | "above three times its share" | EP `core/ratelimit/limiter.py` (hard cap = 3 x share over ALL weights, strict >) | **fixed** wording (share of the whole pie) |
| 15 | worked example 350/150/120, weights 2/1/1 -> refuse, refuse, serve | | limiter code (usage excludes the new unit; 351 > 300, 151 > 150, 121 <= 150) | ok |
| 16 | queue: priority then arrival, T = 30 s, lease 120 s renewed every 30 s, cold wait 90 s (Modal config) | | EP `core/admission/ledger.py`, `core/gateway/gate.py`, `settings.py`, `configs/serve/modal/gateway.tmpl.yaml`; CL 148 | ok |
| 17 | 0.087 lost (0.838 -> 0.751); T = 30 s is a choice | | N16 §9.7; N30 decision 1 | ok |
| 18 | Modal 303 after ~150 s; 200 after 246 s for 240 s start | | N35 S3 | ok |
| 19 | entry overhead: run A +0.13 s at 8 streams; run B +0.30 / 0.43 / 0.49 s; TPOT p95 25.3 vs 26.1, 46.5 vs 45.1 ms | | N38; `docs/report/figures/data/ch08-s7.csv` (0.8147 - 0.3252 = 0.4895) | ok |
| 20 | fig 2 caption "run A measured only the Modal path" | | N38 (run A also kept direct level 8 = 0.12 s, used in the text) | **fixed** caption |
| 21 | 13-49 % of 1 s budget; ~1 USD per level | | N38 §2-3 | ok |
| 22 | endpoint ADR-0003 requires pinned region; check pool not pinned | | `docs/serve/adr/0003-*.md` Consequences ("every pool definition pins a region"); pool.py has no `region=`; CL 132 (no pin, latency not under test) | ok (writer's inference confirmed). ADR text also says "region is not pinned unless asked" = Modal's default, not a contradiction. Text now says "the endpoint's ADR-0003" (project ADR-0003 in docs/adr is a different decision, cited by CH1) |
| 23 | relay retries once on no status/429/503/5xx; 400/401 not; then 502; SSE error after first byte; 300 s window | | EP `relay.py`, `settings.py`, `adapters/memory/telemetry.py`; CL 145 | ok |
| 24 | 429 vs 503 docs/SDK disagree | | CL 134, 145 | ok |
| 25 | HTTP client follows redirects, long read timeout | | EP `adapters/http_upstream.py` (600 s) | ok |
| 26 | pool: Server class, target_concurrency 0, max 4, max_concurrency = slots, Volume, 60 s idle, proxy token | | EP pool.py; CL 134, 150 (401 without token) | ok |
| 27 | embedding sidecar 0.12 first, LLM 0.75 second; 1.2 GB; time slicing | | N26 | ok |
| 28 | 0.2 calls/s "about 2.5 times" 0.08 | | N26 says ~2.6x (0.2 / 0.0764) | **fixed** to 2.6 |
| 29 | 0.904 ± 0.020 vs 0.906 ± 0.017; p95 54-63 ms; ladder -0.02 at 1, -0.03 at 2, 0.462 at 20, p95 319 ms | | N26 results | ok |
| 30 | VLM co-host 0.508 ± 0.028; KV 28.8k, 98 %, queue 11; 6.0 GB | | N26 25c | ok |
| 31 | VL text 0.664 ± 0.069; prefill 3,263 vs 5,006 (-35 %); TTFT p50 825 vs 396 ms; vLLM 0.888 1 seed | | N26 26a, 26c | ok |
| 32 | VLM pool 350 users SGLang 0.971 ± 0.038, 0.756 at 400; vLLM 300 1.000, 0.719 at 400; TTFT 2 s; ~1 req/s = 20x 0.05 | | N28 | ok |
| 33 | VLM on demand, 10 min idle, borrows a GPU (decision 6) | | N30 §3 | ok |
| 34 | embedding alone 68.8 calls/s p95 60 ms (vLLM), 59.8 / 82 ms (SGLang), 34-37k tok/s; 172x; 24-26 min vs ~7 h | | N29 | ok |
| 35 | ~300 users per GPU "between the measured points K = 1, 2, 4" | | N30 §7-8: extrapolated from 2 and 4 for other K | **fixed** wording |
| 36 | scaler signal in-flight not GPU utilisation | | N25 §3 | ok |
| 37 | rules table design column | | N25 §3; SIM | ok |
| 38 | rules as built: >= 70 % of capacity or oldest >= 5 s for 1 min, or refusal; cooldowns 120 / 600 s (20 / 60 in checks); idle < 10 % for 10 min; min_replicas 0 in checks | | EP `core/scaling/policy.py`, `rules.py`, `configs/serve/prometheus/rules.yml`, `configs/serve/scaler.example.yaml`, `configs/serve/modal/scaler.tmpl.yaml` | ok (wording of "for 1 minute" clarified) |
| 39 | trigger is 70 % of slots (5.6 of 8), not of the edge | | policy.py: capacity = ready x max_inflight_per_replica | ok (writer's inference confirmed) |
| 40 | "slot rule therefore fires well above the edge" | | inference from N32 (1.7-2.2 in flight, peak 9, FP8 pool) | **softened**: marked as our reading, untested; queue-age rule and peaks may fire earlier |
| 41 | idempotent; slots removed before a replica goes; scale from zero on refusals | | EP `core/scaling/service.py` docstring and lines ~181-194; CL 135, 137 | ok |
| 42 | warm schedule 2 replicas 08:30-18:00 weekdays | | EP `configs/serve/scaler.example.yaml` | ok |
| 43 | sim inputs: edges, 4 min start billed, 1.1 USD/h, profiles | | SIM; script | ok |
| 44 | sim table 57/106/26/29, savings 46/75/72 %, violations 0/0/5, worst 1.00/0.22/4.36 | | SIM rerun: 57.09, 26.40, 29.19; 105.6 | ok |
| 45 | 4 replicas from ~08:45 to 17:40; static 1 x L4 563 min over | | `ch08-autoscale-weekday.csv` (billed 4 from min 522 = 08:42, ready 08:46, to 17:42); SIM | ok |
| 46 | spike walk-through 320 / 540 / 448 / 980 = 4.36 x 225 / 5 minutes | | script profile_spike, rerun | ok |
| 47 | weekday no violating minute "for start times up to 6 minutes" | | rerun: 0 up to 7 min, 1 at 8 min | **fixed** to 7 |
| 48 | note 25 first reported 3 min, 4 violations | | N25 §4; N32 | ok |
| 49 | endpoint pool 235 s first deploy | | CL 143 | ok |
| 50 | "about 257 s in case A without a snapshot" | | CL 148 says "Without a snapshot a cold start is ~257 s", not tied to case A | **fixed** text and fig label (`ch08-coldstart.csv`, `ch08_extract.py`); figure redrawn |
| 51 | fig coldstart label "SGLang, 6 runs (note 32)" | | N32 does not give a run count (inputs list 5 SGLang runs, 28a excluded) | **fixed** (count removed) |
| 52 | Modal docs: SGLang 17 s vs 84 s, 1 GiB; single-GPU snapshots | | N24 (vendor figures) | ok |
| 53 | snapshot flags, 3 warm-up chats, resume endpoint; 291 / 26 / 14 s; 0.17 USD | | CL 144; EP pool.py | ok |
| 54 | modal-client #4132 restore segfault on one H100 case | | CL 134, 144 | ok |
| 55 | case A: 503 at 30 s, 200 21 s later; with 90 s wait 200 after 60 s | | CL 146, 148 | ok |
| 56 | scale-down 126 s for 60 s window, 354 s for 300 s | | N36 | ok |
| 57 | 26.4 USD/day per warm replica; 2 x 9.5 x 1.1 = 20.9 | | arithmetic | ok |
| 58 | Batch API limits 50,000 / 100 MB, endpoints, 24 h, invalid line fails before queueing, department isolation | | EP `core/batch/service.py`; CL 128 | ok |
| 59 | X-Priority: batch; Redis ticket behind chat; DynamoDB batch_reserve, serverless reserves 1 | | EP `adapters/http_gateway_client.py`, `dynamo_admission.py`, `configs/serve/serverless/gateway.yaml` | ok |
| 60 | at-least-once, idempotent count, DynamoDB transaction | | CL 128, 136 | ok |
| 61 | retry on 408/429/5xx/no status; backoff U(0, min(60, 2·2^(n-1))); 4th failure -> DLQ; 400 -> errors.jsonl | | EP `core/batch/retry.py` | ok |
| 62 | fake-engine batch checks 12/12, 2 to DLQ, sweeper | | CL 130, 131 | ok |
| 63 | laptop variant components; region ap-southeast-1 | | CL 134; EP terraform `variables.tf` | ok |
| 64 | "The same configuration files serve both" | | laptop uses `configs/serve/modal/*.tmpl.yaml`, AWS renders `terraform/configs/*.tftpl` | **fixed** ("same YAML schema, own templates") |
| 65 | Terraform 55 resources, llmep-*; Lambda timeouts 900 / 60 s; SQS batch 1; sweeper 5 min; scaler 1 min, 55 s; 2 tables; S3 14 days; DLQ alarm; budget 1 USD | | CL 141, 142, 149; EP terraform | ok |
| 66 | "Modal token in two encrypted parameters" (implied part of Terraform) | | README: created by hand, read via data source | **fixed** wording |
| 67 | AWS checks: /health 200 ~2.3 s cold, 401, 503 pool at 0; two fixes | | CL 142 | ok |
| 68 | account limit 10 concurrent Lambda executions; scaler 45 s of each minute, timeout 55 s, no reserved concurrency | | `src/ops/serve/aws/README.md`; CL 141 | ok (logic of the paragraph rewritten: reserved concurrency is not a consequence of streaming) |
| 69 | Little: C = 8.3 at 1,200 (R 2.45, Z 351.5); 9.1-11.7 scaled; 640: 4.4 and "4.9 to 6.3" | | CH1 Eq. 1, R and Z; N32 §3 | **fixed** 4.9 -> 4.8 (1.7 x 640/225 = 4.84) |
| 70 | quota request 10 -> 1,000 open; ~85x 11.7 | | docs/plan/deliverables.md | ok |
| 71 | nine cases, sampler invariant, case A < 120 s, H 200 tasks, I stall 45 s | | EP `scripts/serve/modal_check.py`; CL 133, 148, 150 | ok |
| 72 | cases table results (B 8->16, 153 / 1,167; C 32, 71 %; E 1.7 s; G 24; H 200/200 28 s, 4/4) | | CL 146, 150, 151 | ok |
| 73 | caption "in three batches" | | batches 1-3 (CL 146, 150) plus a rerun of H (CL 151) | **fixed** |
| 74 | batch 1 five script bugs; C failed twice (249,000 answers, 15 min too short) | text implied C in batch 1 | CL 146 (bugs), 150 (C, later batches) | **fixed** wording |
| 75 | batch 0 four fixes | | CL 143 | ok |
| 76 | case H race, 20 of 200 in 30 min, fix 2 s delay < 5 min | | CL 150; EP `core/batch/worker.py` | ok |
| 77 | cost 0.74 USD batch 1; ~4.5 USD of 30 | | CL 146, 151 | ok |
| 78 | gateway SLO run: standard 0.73/0.83/0.83/0.87, relaxed 1.00/1.00/0.96/1.00, mean conc 2.4, TPOT p50 34-37 ms, TTFT p50 0.45-0.47 s, 22-158 requests | | CL 152 | ok |
| 79 | "so the cause is the latency of a request" (TTFT p50 and TPOT p50 both pass standard) | | CL 152 reading; TTFT p95 1.26-1.35 s | **softened**: our reading; added TTFT p95 > 1 s; cause not split (network, proxy, bf16) |
| 80 | 8 x 21.8 / 1.8 = 97 users per replica (CL says ~90) | | arithmetic; CL 152 | ok (writer's choice kept) |
| 81 | cost table users per USD/h 205 / 290 / 270 | | CH6 and arithmetic give 205 / 291 / 273 (CAP rounds to ~290 / ~270) | **fixed** to match CH6 |
| 82 | USD per 1,000 user-hours 4.89 / 3.44 / 3.67 | | 1.1/225, 2.2/640, 4.4/1,200 | ok |
| 83 | weekday 9,800 user-hours; 57.1 -> 5.83; 105.6 -> 10.78; weekend 1,200 user-hours, 22.0 / 88.0 | | SIM rerun | ok |
| 84 | note 39 L4 0.80 USD/h (0.222 per 1,000 s); 27 % lower | | N39; 0.8/1.1 = 0.727 | ok (writer's choice kept) |
| 85 | Mac setup and table (C = 1-8) | | N39 | ok (table folded into a sentence to save space; all p50/p95/throughput values kept) |
| 86 | ~0.65 s per extra request "because prompts are prefilled one after another" | | N39 reading, not profiled | **softened** ("which note 39 reads as") |
| 87 | 8.8 s request, U = 41 | | 0.75 + 256/31.9; Eq. 1 | ok |
| 88 | EC2 mac2-m2.metal 0.878 USD/h, 24 h min, 3.89 USD per M tokens | | N39; CL 147 | ok |
| 89 | L4 best case 1,122 tok/s (SGLang, C = 32, 100-200 / 256 tokens); 0.27 USD per M | | N21 session 20a | ok |
| 90 | failure table rows | | CL 130, 131, 138, 140, 145, 146, 148, 150, 151; N24 (GPU functions preemptible) | ok |
| 91 | summary: 235-291 s -> 14-26 s | | CL 143, 144, 148 | ok (writer's choice kept) |

## Style audit (STYLE.md)

- Contrast template "X, not Y": 12 uses, up to 3 per section; cut to at most 1-2 per section (intro, pools, Mac).
- Run-in headers: 10 `\paragraph{}`; removed "Rules." (first block of its section).
- Filler: "A serving system is judged by what happens when a part breaks" removed; no "honest", "clearly", "by design" in prose.
- Spine term "users": first use now points to Section 1.2 (`sec:ch01-slo`); Eq. 1 and Tables 1 / 3 of Ch1 already cited by `\ref`.
- Unsupported mechanisms softened: slot-trigger timing (#40), cause of the gateway SLO misses (#79), Mac TTFT growth (#86).
- Terms: "scaling simulation" vs the Ch4 "simulator" kept apart as the writer set it; "endpoint's ADR-0003" vs project ADR-0003 disambiguated.
- Layout: failure section moved before the cost section with its table (the table had floated past the start of Chapter 9); Lambda figure source moved up (was on a page after the cases table, which sat on a half-empty float page); Mac table folded into the text. Figures: autoscale-day legend no longer covers the lunch dip, batch diagram top whitespace trimmed, deployment box text no longer touches the border. Build: 0 errors, 0 undefined, 0 Overfull.

## Writer's conflict choices, kept

Cold start shown as 235 / 257 / 291 s; simulation 4 min; 1.1 USD/h with the 27 % note; ~97 vs ~90 users per replica. No better-sourced value found.

## Items for a human check

- `src/serve/apps/serverless/scaler.py` line 7 still says "Keep reserved concurrency at 1" (CL 139), but the README and CL 141 say the scaler cannot reserve concurrency. Code comment stale.
- The AWS template's `cold_start_timeout_s: 90` (commit 32f61ae) postdates the apply of CL 142; whether it is applied is unknown (CL 149 says nothing applied since).
- 257 s cold start without a snapshot: CL 148 gives no run id; confirm which run it came from.
- `pool.py` docstring points to `configs/engines/sglang-default.yaml` but hard-codes the flags.
- Chapter length about 17.7 pages after trims (below).

## Flow figures (added; code in `figures/src/ch08_figs.py`, no data files)

| fig | element | source | verdict |
|---|---|---|---|
| flow-request | order auth, route, fair share, slot, relay, release; 401/404/429/503/502 | EP `core/gateway/service.py`, `relay.py`, `gate.py` | ok |
| flow-request | T = 30 s, 90 s when pool has no replica; lease renewed every 30 s | `gate.py` (`renew_every_s=30`), `service.py` (`pool_empty`), text of 8.2; ch8 slots paragraph | ok |
| flow-request | retry once on no status, 429, 503, 5xx | `relay.py` `is_retryable` | ok |
| flow-scaler | up: 70 % of slots for 1 min, oldest ticket 5 s, refusal at once; down: queue empty, under 10 % for 10 min | `core/scaling/rules.py`, `service.py` (`overload_for_s`, `idle_fraction`), Table 8.1 | ok |
| flow-scaler | cooldown 120 s up / 600 s down; max 4; idempotent; slots taken away before a replica goes | `ScalerSettings`, text 8.4, `pool.py` max_containers | ok |
| flow-scaler | ready = containers that answer; capacity = ready x slots | `adapters/modal_scaler.py` (`ready_replicas`), `service.py` `_sync_capacity` | ok |
| flow-scaler | start 235 / about 257 s, restore 14 to 26 s | CL 143, 144, 148 | ok |
| flow-coldstart | lane A steps (image, setup, weights, CUDA graphs) | note 32 s1 | ok |
| flow-coldstart | lane B: 3 warm-up chats, release GPU memory, snapshot, 291 s | CL 144 | ok |
| flow-coldstart | lane C: /resume_memory_occupation, 26 and 14 s | CL 144 | ok; bar C drawn at 26 s |
| flow-failure | SSE error after first byte; 400/401 no retry then 502; retry fails -> 502 + Retry-After | `relay.py` (non-retryable also ends in 502) | ok |
| flow-failure | batch: retry on 408, 429, 5xx or no status; 4 attempts; delay up to 2 x 2^(n-1), cap 60 s; DLQ; errors.jsonl | `core/batch/retry.py` | ok |
| flow-failure | no fallback pool | no such code in `core/` | ok (stated as "no second pool is tried") |
| flow-bench | closed loop, think time, seeded, warm-up not counted, failure = miss | `scripts/serve/slo_check.py` header | ok |
| flow-bench | standard tier TTFT 1 s, TPOT 50 ms; pass 0.90; 3 seeds mean - sd | note 25, `configs/slo.yaml`, CH1 | ok |
| flow-bench | 1.1 USD per L4-hour assumed | CH8 Table 8.2 | ok |

Float parameters (`topfraction` etc.) were added to `common/macros.tex` and `\figs` (short caption for the list of figures); the chapter grows by 2 pages in the whole report (86 to 88).

## Chapter 1 forward references (not edited here)

- CH1 §1.1 (line 17) points to Chapter 9 for the 1.1 USD per L4-hour price; the price and its alternative (0.80 USD/h, note 39) are discussed in §8.10 (`sec:ch08-cost`).
- CH1 contributions (line 100): "The model pool runs on Modal and the other parts are Terraform for AWS" reads as if the nine checks ran on AWS. They ran on the laptop stack with the pool on Modal; on AWS only /health, 401 and a 503 were checked (§8.7).
- CH1 cites ADR-0003 (project `docs/adr/0003-capacity-planning-first...`); CH8 cites the endpoint's ADR-0003 (`docs/serve/adr/0003-pools-by-url...`). CH8 now names it "the endpoint's ADR-0003"; CH1 could say "project ADR-0003".
- CH1 Q5 / contributions (cases A-I, 291 -> 14-26 s, race 20 of 200, 28 s) match CH8.
- CH1 and CH6 numbers used in CH8 (225, 640, 1,200, R = 2.45 s, Z = 351.5 s, 205 / 291 / 273 users per USD/h) match. CH8 does not use 147,456 B/token.

## System figures (Step 171)

The Step 171 figures, the move of the chapter text to the code and their checks are in `qa/08-factcheck-system.md`.

## Undefined references

None: `sec:ch09` and `sec:ch10` are defined by the chapter 9 and 10 stubs. CH8 references them in §8.8 and §8.12; they must keep these labels.

> Reprice (2026-10-23): every price-dependent number in this file (1.1 USD/h, users per USD/h, USD per 100 users, scaling-simulation costs, "27 % lower") is superseded by `reprice.md`; the base is now 0.80 USD per L4-hour, GPU only.

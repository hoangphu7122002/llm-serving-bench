# Deliverables plan: slides, report, seminar (agreed 2026-10-23)

Decisions come from a grilling session on 2026-10-23. Deadlines are from the course page: "Due 12:00 AM" means midnight at the start of the named day, so the real cut-offs are the end of **Sat 07/11** and the end of **Fri 11/12**. Internal deadlines are one day earlier.

## What has to be handed in

| When | Item | Notes |
|---|---|---|
| 06/11 (due 08/11) | **3 introduction slides**: topic, data sources, problems | 3 slides exactly |
| 11/12 (due 12/12) | **Mini-project (40 %)**: final report (.pdf), source code, mini-project slides, link to the mini-project video | slides: any number of pages |
| 11/12 | **Seminar**: seminar slides **different** from the mini-project slides, link to a seminar video **different** from the mini-project video | topic *KV Cache Management Techniques for Efficient LLM Inference* |

The grade shares on the course page (mini-project 40 %, the seminar share not copied) and the video length are still to be read from the course page.

## Decisions

- **Spine of everything:** capacity and system. *How many users per GPU and per dollar at each SLO, and the system that serves them.* Trace, paper model, measurement, optimisation, multi-GPU, then the endpoint as the chapter that turns the results into a running service.
- **Language:** English for the report and the slides.
- **Report is a study document:** long on purpose (target 100-130 pages), every concept explained from the start, a worked number and a "reading" after each table, and **many figures** (target 60-80; the servant-thesis reports TT1 and TT2 have 57 and 84 pages and 23 figures).
- **Tooling:** LaTeX as in `~/Desktop/stuff/servant-thesis/latex` (XeLaTeX, latexmk, biblatex, BK report class, `make pdf`, `make overleaf`), a `\fig` macro like `\servantfig`.
- **Quality loop:** every chapter gets a fact-check pass against the repo notes and primary sources; uncertain claims are removed or marked; no number without a source.
- **Seminar** is a separate piece, broader than six theory parts: more papers per part with a comparison table, three kinds of evidence (theory, our own measurements, negative results), plus **multimodal KV, architectures that shrink the KV cache, and prefix-cache side channels**, and a section on how vLLM, SGLang, TensorRT-LLM and NVIDIA Dynamo manage and offload KV. The endpoint is not part of the seminar.
- **Slides** are built with the Slides artifact on the Momos design system **without the logo, name or mascots**; the 3 intro slides first.

## Coverage matrix

`●` full, `◐` short, `○` none.

| Work done | 3 slides | Mini-project slides | Report | Seminar |
|---|---|---|---|---|
| Trace analysis, 49.1 M rows (7 steps, 4V) | ● | ● | ● | ○ |
| DuckDB vs Polars vs PySpark (note 40) | ◐ | ● | ● | ○ |
| Paper model (roofline, KV bytes/token, Little's law) | ◐ | ● | ● | ● |
| 1×L4 measurement, SLO table, users per GPU | ● | ● | ● | ○ |
| 1-GPU techniques (FP8, FP8 KV, prefix cache, chunked prefill, speculative decoding) | ○ | ● | ● | ● |
| Engines (SGLang, vLLM, TensorRT-LLM) | ○ | ● | ● | ○ |
| Multi-LoRA | ○ | ● | ● | ○ |
| Multi-GPU: length-aware routing, TP, PD, MoE | ○ | ● | ● | ● |
| KV offload and reuse (note 20 simulation, framework research, GPU runs) | ○ | ● | ● | ● |
| Embedding and VLM pools, system design v1/v2 | ○ | ● | ● | ○ |
| Endpoint: gateway, scaler, Batch API | ◐ | ● | ● | ○ |
| Real-GPU checks (9 cases), GPU snapshot, cold-start wait | ◐ | ● | ● | ○ |
| AWS serverless and the 10-Lambda limit | ○ | ● | ● | ○ |
| SLO through the gateway, cost, Mac measurement | ○ | ● | ● | ○ |
| KV cache theory and survey (paged, radix, GQA/MLA, quantisation, eviction, offload, transfer, multimodal, hybrid, side channels) | ○ | ○ | ◐ | ● |

## Report chapters

1. Introduction (problem, SLO tiers, 4V, research questions, contributions)
2. Background and Related Work (prefill and decode, KV cache, engines, PagedAttention, overview of KV and offload)
3. Workload: Trace Analysis (49.1 M requests, seven steps, DuckDB/Polars/Spark)
4. Performance Model (roofline, KV bytes per token, Little's law, predicted users)
5. Single-GPU Optimisation (FP8 and FP8 KV, prefix cache, chunked prefill, speculative decoding, engines, 1×L4 SLO table)
6. Multi-GPU (length-aware routing, tensor parallelism, prefill/decode split, MoE, multi-LoRA)
7. KV Cache Frameworks and Offloading (vLLM, SGLang HiCache, TensorRT-LLM, Dynamo; offload and PD experiments)
8. Serving System (gateway, autoscaler, Batch API, GPU snapshot, Modal and AWS, nine real-GPU cases, the 10-Lambda limit)
9. Evaluation (users per GPU and per dollar, SLO through the gateway, cost, Mac)
10. Discussion, Limitations, Conclusion

Front matter: cover, contents, abbreviations. Back matter: references, appendices (reproduction commands, full tables).

## Experiments still to run (GPU credit about 24 USD on 2026-10-23; each batch needs approval)

| # | Experiment | GPU | About USD |
|---|---|---|---|
| 1 | KV offload off/on (SGLang HiCache or vLLM + LMCache) | L4 | 1 |
| 2 | Same with a larger working set | L40S or H100 | 3-4 |
| 3 | Prefill/decode split with Dynamo, NIXL and the KV-aware router | 2×H100 NVLink | 8-10 |
| 4 | TensorRT-LLM against vLLM and SGLang, with its KV reuse and offload | L40S or H100 | 3-4 |
| | Reserve (AWS reruns of cases B and H, last SLO run, setup failures) | | about 5 |

Offload only helps when the live KV does not fit the GPU pool, so experiment 2 needs a workload that overflows the pool; "no gain" is also a valid, reportable result. Dynamo's KV block manager has no SGLang support in the docs read (v1.2.0), so the Dynamo run uses vLLM or TensorRT-LLM.

## Schedule

| Period | Work |
|---|---|
| 23-31/10 | Content of the 3 intro slides; LaTeX scaffold in `report/`; chapters 1 and 3 and the figures that already exist |
| 01-06/11 | Build and review the slides, **submit 06/11**; chapters 2 and 4 |
| 07-15/11 | Chapters 5 and 6; GPU experiments 1 and 2 |
| 16-22/11 | Chapter 7: Dynamo and TensorRT-LLM; GPU experiments 3 and 4 |
| 23-29/11 | Chapters 8 and 9 with the latest numbers; AWS reruns of B and H once the Lambda quota is raised |
| 30/11-06/12 | Chapter 10, fact-check of the whole report, figures, seminar slides |
| 07-10/12 | Record two videos, export the PDF, pack the code |
| **11/12** | **Submit** |

## Open items

- Grade shares and video length from the course page.
- Lambda concurrency quota request (10 to 1000) is open; AWS cases B and H wait for it.
- Slide tool: the Slides artifact on the Momos design system (no logo), exported to .pptx or PDF.

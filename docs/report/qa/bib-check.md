# Bibliography check: docs/report/common/references.bib

Audit date 2026-10-24. No entry was edited or deleted in the .bib file. Nothing was verified online; this is a static check plus the earlier factcheck notes.

## Summary counts

- 53 entries: 9 @misc (web pages), 25 @inproceedings, 19 @article.
- 0 duplicate keys. 1 near-duplicate pair (same arXiv id). 2 related pairs that are different works (see Duplicates).
- 53 distinct keys cited in chapters/*.tex (116 \cite calls). 0 cited keys missing from the bib. 0 entries uncited (every entry is cited at least once, so \nocite{*} in main.tex adds nothing).
- 8 entries use "others" (truncated author list), 0 contain TODO or "?" placeholders, 5 carry "needs a human check" notes.
- Project-added entries: 4 (ch3) + 4 (ch5) + 4 (ch6) + 23 (ch2) + 7 (ch7) = 42. 11 older entries come from the scaffold (commit 09ea7de) and ch1 (2 entries: williams2009roofline, little1961proof).

## Duplicates

- Duplicate keys: none.
- Near-duplicate (same work, two keys): `sheng2023slora` (ch2) and `sheng2024slora` (ch6), both arXiv:2311.03285. **Fixed (audit C, 2026-10-24):** the `sheng2023slora` entry was deleted and `sheng2024slora` got `ids = {sheng2023slora}`, so the ch2 \cite resolves to the MLSys 2024 entry without a .tex edit; S-LoRA now prints once. Counts below were taken before this fix (53 entries, now 52).
- Related but different works (keep): `agrawal2023sarathi` (SARATHI, arXiv 2308.16369) vs `agrawal2024sarathi` (Sarathi-Serve, OSDI 2024); `dao2022flashattention` vs `dao2023flashattention2`; `leviathan2023speculative` vs `chen2023speculative` (two independent speculative-decoding papers); `nvidia2026dynamo` (docs) vs `nvidia2025dynamoblog` (blog).

## Missing in bib / unused

- Cited in .tex but missing from bib: none.
- In bib but never cited: none. (Cited only once, in one chapter: most ch6/ch7 entries; see table.)
- Note: only plain \cite is used (116 times); no \textcite/\parencite/\citeauthor.

## Missing fields

Required-field check (author/title/year, journal/booktitle) passes for all 45 non-@misc entries. Issues:

- Truncated author lists ("and others"): `micikevicius2022fp8`, `ye2025flashinfer`, `pope2022scaling`, `sheng2023slora`, `liu2024cachegen`, `yao2024cacheblend`, `reddi2020mlperf`, `fu2024serverlessllm`. Prints as "et al." in biblatex, acceptable, but full list is not stored.
- @inproceedings with no pages: all of them except `schroeder2006open`. @article `williams2009roofline`, `little1961proof` have volume/number/pages. Pages are optional for numeric style.
- No arXiv/DOI in `yu2022orca`, `raasveldt2019duckdb`, `zaharia2012rdd`, `schroeder2006open` (no note). No DOI/eprint field anywhere; arXiv ids are only in `note` or `journal` text.
- arXiv preprints put "arXiv preprint arXiv:ID" in the `journal` field (qin2024mooncake, qwen2025qwen3, li2025eagle3, micikevicius2022fp8, shazeer2019mqa, deepseek2024v2, chen2023speculative, agrawal2023sarathi, dao2023flashattention2, pope2022scaling, sheng2023slora, yao2024cacheblend, liu2024andes, griggs2024melange, liu2025lmcache, shoeybi2019megatron, wang2024burstgpt). Works, but wrong type for biblatex (should be @misc/@online with eprint). `qin2024mooncake` and `yao2024cacheblend` may have a venue version (not checked, not filled from memory).
- Nine @misc web entries have no author and no `urldate` field; the read/check date is only in `note` (2026-10-23). They have url (in howpublished) and year. `vllm2026docs`, `sglang2026hicachedocs`, `nvidia2026tensorrtllm`, `nvidia2026dynamo`, `nvidia2026nixl`: year 2026 is the read year, page is undated and "latest".
- Placeholder notes saying "needs a human check": `stojkovic2025dynamollm` (author list), `wang2024burstgpt` (author list), `ye2025flashinfer` (author list shortened). "author list shortened": pope, sheng2023slora, liu2024cachegen, yao2024cacheblend, reddi, fu2024serverlessllm.
- Syntax: file parses by eye, braces balanced, no stray characters (the earlier closing-brace merge bug was fixed in 3f21f87).

## Project-added entries needing human check

Source of statements: docs/report/STATUS.md and docs/report/qa/0{2,3,5,6,7}-factcheck.md. "Not checked" means no source check is recorded in those files.

| Key | Ch | Short title | Status | What to verify |
|---|---|---|---|---|
| stojkovic2025dynamollm | 3 | DynamoLLM (HPCA 2025) | needs human check | Full author list and order, venue (HPCA 2025), year, pages; STATUS says "from memory". Confirm it is the source of the Azure 2024 trace. |
| wang2024burstgpt | 3 | BurstGPT dataset | needs human check | Author list (from memory), arXiv 2401.17644 id; check if a venue version exists. |
| raasveldt2019duckdb | 3 | DuckDB | needs human check | Authors, SIGMOD 2019 booktitle, pages, DOI; STATUS says "from memory". |
| zaharia2012rdd | 3 | Spark RDD | needs human check | Authors, NSDI 2012 (9th), pages; "from memory". |
| leviathan2023speculative | 5 (also 2) | Speculative decoding | needs human check | Authors, ICML 2023 (40th), arXiv 2211.17192, pages/PMLR volume. No source check recorded (ch5 factcheck calls it textbook). |
| li2025eagle3 | 5 (also 2) | EAGLE-3 | needs human check | Authors, arXiv 2503.01840, whether a venue version exists. Ch2 factcheck says authors/arXiv matched. |
| micikevicius2022fp8 | 5 (also 2) | FP8 formats | needs human check | Full author list ("others"), arXiv 2209.05433. |
| ye2025flashinfer | 5 (also 2) | FlashInfer | needs human check | Full author list ("others", flagged in note), MLSys 2025 venue, arXiv 2501.01005. |
| hu2022lora | 6 | LoRA | needs human check | Authors, ICLR 2022, arXiv 2106.09685. Not checked (STATUS: "4 new entries to verify"). |
| shoeybi2019megatron | 6 | Megatron-LM | needs human check | Authors, arXiv 1909.08053; any venue version. Not checked. |
| shazeer2017moe | 6 | Sparsely-gated MoE | needs human check | Authors, ICLR 2017, arXiv 1701.06538. Not checked. |
| sheng2024slora | 6 | S-LoRA (MLSys 2024) | needs human check | Authors, MLSys 2024, arXiv 2311.03285; also resolve duplicate with sheng2023slora. Not checked. |
| vaswani2017attention | 2 | Attention Is All You Need | needs human check | Venue NeurIPS 2017 (qa/02 flags), authors matched arXiv 1706.03762. |
| shazeer2019mqa | 2 | Multi-query attention | needs human check | arXiv 1911.02150 only; authors matched arXiv. |
| ainslie2023gqa | 2 | GQA | needs human check | Venue EMNLP 2023 (flagged), arXiv 2305.13245. |
| deepseek2024v2 | 2 | DeepSeek-V2 | needs human check | Corporate author form, arXiv 2405.04434; matched arXiv. |
| lin2024awq | 2 | AWQ | needs human check | MLSys 2024 venue, arXiv 2306.00978. |
| frantar2023gptq | 2 | GPTQ | needs human check | ICLR 2023 venue, arXiv 2210.17323. |
| chen2023speculative | 2 | Speculative sampling | needs human check | arXiv 2302.01318, venue version. |
| agrawal2023sarathi | 2 | SARATHI | needs human check | arXiv 2308.16369 only; authors matched. |
| dao2023flashattention2 | 2 | FlashAttention-2 | needs human check | arXiv 2307.08691; ICLR 2024 version exists? Not recorded. |
| pope2022scaling | 2 | Scaling Transformer inference | needs human check | MLSys 2023 venue (flagged), full authors ("others"), arXiv 2211.05102. |
| sheng2023slora | 2 | S-LoRA (preprint) | merged | Entry removed; now an alias (`ids`) of sheng2024slora. Check the sheng2024slora row instead. |
| liu2024cachegen | 2, 7 | CacheGen | needs human check | SIGCOMM 2024 venue, pages, full authors ("others"), arXiv 2310.07240. |
| yao2024cacheblend | 2, 7 | CacheBlend | needs human check | Venue (EuroSys 2025? flagged), full authors ("others"), arXiv 2405.16444. |
| liu2025lmcache | 2, 7 | LMCache | needs human check | arXiv 2510.09665, author list (qa/02 says correct), key was renamed from cheng2025lmcache. |
| gim2024promptcache | 2 | Prompt Cache | needs human check | MLSys 2024 venue, arXiv 2311.04934. |
| reddi2020mlperf | 2 | MLPerf Inference | needs human check | ISCA 2020 (47th) venue (flagged), full authors ("others"), arXiv 1911.02549. |
| schroeder2006open | 2 | Open vs closed | needs human check | Pages 239-252 (flagged), NSDI 2006 (3rd), no DOI/URL. |
| agrawal2024vidur | 2 | Vidur | needs human check | MLSys 2024 venue (flagged), arXiv 2405.05465. |
| liu2024andes | 2 | Andes | needs human check | arXiv 2404.16283; numbers come from v2 (stated in note); venue version. |
| griggs2024melange | 2 | Melange | needs human check | arXiv 2404.14527; venue version; matched arXiv. |
| fu2024serverlessllm | 2 | ServerlessLLM | needs human check | OSDI 2024 year (flagged: arXiv comment shows OSDI'24, year not shown), full authors ("others"), arXiv 2401.14351. |
| nvidia2026tensorrtllm | 2, 7 | TensorRT-LLM KV cache docs | needs human check | URL still resolves, doc version (shows "latest"), year 2026 = read year, access date 2026-10-23 only in note. |
| nvidia2026dynamo | 2, 7 | Dynamo docs | needs human check | URL gave no content to the fetcher (README used); confirm page content, version, year, access date. |
| sglang2025hicacheblog | 7 | HiCache blog | needs human check | Exact title (fetched via summariser), author Zhiqiang Xie, date 2025-09-10, URL. |
| sglang2026hicachedocs | 7 | HiCache docs | needs human check | Page title, no version or date shown, year 2026 = read year, URL (docs.sglang.io). |
| vllm2026offloadblog | 7 | vLLM KV offloading blog | needs human check | Exact title, authors Ozeri and Harnik (IBM), date 2026-01-08, URL. |
| vllm2026docs | 7 | vLLM KV offloading guide | needs human check | Page title, "latest" dev docs version, year 2026 = read year, URL. |
| nvidia2024gh200offload | 7 | GH200 multiturn blog | needs human check | Title, date 2024-10-28, URL; vendor numbers. |
| nvidia2025dynamoblog | 7 | NVIDIA Dynamo blog | needs human check | Title (URL slug says "introducing", title does not), date 2025-03-18, URL. |
| nvidia2026nixl | 7 | NIXL repository | needs human check | Title ("NVIDIA Inference Xfer Library (NIXL)" per fetch vs "NIXL: ..." in bib), release version (none shown), year, access date. |

Scaffold entries (commit 09ea7de) are still unchecked per STATUS.md: kwon2023pagedattention, zheng2024sglang, yu2022orca, agrawal2024sarathi, zhong2024distserve, patel2024splitwise, qin2024mooncake (journal field holds arXiv text; Mooncake venue version not checked), qwen2025qwen3, dao2022flashattention. Ch1 entries williams2009roofline and little1961proof (volume, pages, year) also have no recorded check.

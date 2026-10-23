---
marp: true
theme: momos
title: Mini-project slides (outline)
paginate: true
size: 16:9
# OUTLINE ONLY. One slide per heading, about 35 slides. Every [TBD: ...] is something to write:
# fill it, or delete the slide. `make slides-todo` lists what is left and fails while any remains.
# Never invent a number: a figure on a slide comes from results/, docs/notes/ or report/ (name the source in the TBD).
# Layouts and how to edit: slides/README.md. Plan: docs/plan/deliverables.md (coverage matrix, mini-project column).
---

<!-- _class: cover -->
<!-- _paginate: false -->

###### Big Data · LLM serving

# [TBD: project title]

## [TBD: one-line subtitle]

[TBD: author, course (Big Data, HCMUT), date]

---

###### Problem

# Problem and scenario

[TBD: the company, the model (Qwen3-4B-Instruct-2507), 2 to 4 NVIDIA L4, the internal-assistant workload; the question: how many users per GPU and per dollar at each SLO]

---

###### Problem

# The three latency targets

[TBD: table or three cards: strict, standard, relaxed time to first token (0.5 s, 1 s, 2 s) and what each means for a user]

---

###### Data

# 49.1 M requests and the 4V

[TBD: four cards Volume / Variety / Velocity / Veracity, same text as intro-0811.md slide 2]

---

###### Data

# Prompt-length distribution

[TBD: figure results/traces/fig_lengths_cdf.png (or report/figures/fig-ch03-lengths-cdf.png) and one reading sentence]

---

###### Data

# Arrivals

[TBD: figure results/traces/fig_arrivals.png, redrawn larger (report/figures/fig-ch03-arrivals-day.png); reading: bursts, peak hour]

---

###### Data

# Three request classes

[TBD: figure results/traces/fig_classes.png or report/figures/fig-ch03-classes.png; what the three classes are and their share]

---

###### Data

# Prefill versus decode share

[TBD: figure results/traces/fig_prefill_decode.png; reading: how the share changes over the day]

---

###### Data

# DuckDB, Polars, PySpark

[TBD: table of measured times on the 49 M-row trace (source: docs/notes/40-engine-compare.md); one reading line: which tool for which query]

---

###### Paper model

# Roofline

[TBD: diagram or figure: compute-bound prefill, memory-bound decode on the L4; the two numbers that set the roof (source: config/hardware, docs/reference)]

---

###### Paper model

# KV bytes per token

[TBD: formula and the table for the model in bf16 and FP8 (source: GLOSSARY.md, src/predict)]

---

###### Paper model

# Little's law

[TBD: users = concurrency x (think time + response time) / response time, one worked number, predicted users per tier]

---

###### Single GPU

# Techniques

[TBD: table of the techniques tried on one L4 and the gain of each (FP8, FP8 KV, prefix cache, chunked prefill, speculative decoding), source: CHANGELOG.md and docs/notes]

---

###### Single GPU

# FP8 and FP8 KV

[TBD: what each changes (weights, KV bytes), the measured users, the quality check]

---

###### Single GPU

# Prefix cache

[TBD: the +9 points result, the workload that gives it, why it helps prefill]

---

###### Single GPU

# Engines

[TBD: SGLang, vLLM, TensorRT-LLM side by side: users at the standard tier, effort to run; source: docs/notes/22-trtllm.md]

---

###### Single GPU

# SLO table and users per GPU

[TBD: table users per L4 at strict / standard / relaxed, with seeds and the pass rule]

---

###### Multi-GPU

# Length-aware routing

[TBD: the idea (short and long prompts to different replicas), the 4xL4 result, figure]

---

###### Multi-GPU

# Prefill/decode split: a negative result

[TBD: what was tried (notes 17 to 19), why it failed on L4 over PCIe, what would change it (NVLink)]

---

###### Multi-GPU

# MoE and multi-LoRA

[TBD: one 30B-A3B MoE against 4B replicas (note 23); the cost of multi-LoRA]

---

###### KV cache

# KV offload: the HiCache 8 GB result

[TBD: setup, the result with an 8 GB host pool, and why it did not move the numbers (note 20)]

---

###### KV cache

# The 64 GB prediction

[TBD: what the simulation predicts with a 64 GB pool, the assumption behind it, what the HPC Lab run would test]

---

###### Serving system

# Architecture

[TBD: diagram (docs/reference/architecture.md, note 31): gateway, scaler, GPU pool, Batch API]

---

###### Serving system

# A request through the gateway

[TBD: flow of one request: auth, queue, route, stream back; where the time goes]

---

###### Serving system

# Autoscaler

[TBD: signal, thresholds, scale to zero, what it costs when idle (notes 24, 25)]

---

###### Serving system

# GPU snapshot: 291 s to about 20 s

[TBD: before and after bars; how the snapshot works; what it does not fix]

---

###### Serving system

# Waiting for a cold start

[TBD: what the user sees during the 20 s: queue, retry, message; the rule we chose]

---

###### Serving system

# Nine real-GPU checks

[TBD: table of the 9 cases with pass or fail; source: CHANGELOG.md steps 150 and 151]

---

###### Serving system

# AWS serverless and the 10-Lambda limit

[TBD: what ran on AWS, the concurrency quota, what it blocked (cases B and H)]

---

###### Evaluation

# SLO through the gateway

[TBD: the measurement through the gateway on one real L4 against the direct measurement; CHANGELOG.md step 152]

---

###### Evaluation

# Users per GPU and per dollar

[TBD: table: users per GPU and per dollar for each configuration; every number sourced]

---

###### Evaluation

# Cost and the Mac measurement

[TBD: cost per 1,000 users and the llama.cpp run on the Mac (note 39)]

---

###### Closing

# Lessons and limits

[TBD: three lessons and the limits: L4 only, simulated users, think time modelled, BurstGPT timestamp resolution]

---

###### Closing

# Conclusion and future work

[TBD: answer to the question in one line; what we would do with more GPU time]

---
<!-- _class: statement -->
<!-- _paginate: false -->

# Questions

[TBD: one line: repository, report, contact]

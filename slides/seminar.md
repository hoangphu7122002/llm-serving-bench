---
marp: true
theme: momos
title: Seminar slides, KV cache management (outline)
paginate: true
size: 16:9
# OUTLINE ONLY. One slide per heading, about 23 slides. Every [TBD: ...] is something to write:
# fill it, or delete the slide. `make slides-todo` lists what is left and fails while any remains.
# Never invent a number: a figure comes from a paper, a doc in docs/, or our own results (name the source in the TBD).
# Seminar topic: KV Cache Management Techniques for Efficient LLM Inference. These slides must differ from the mini-project slides.
# Layouts and how to edit: slides/README.md. Plan: docs/plan/deliverables.md.
---

<!-- _class: cover -->
<!-- _paginate: false -->

###### Seminar · Big Data

# KV Cache Management Techniques for Efficient LLM Inference

## [TBD: one-line subtitle]

[TBD: author, course (Big Data, HCMUT), date]

---

###### Motivation

# Why the KV cache matters

[TBD: what the KV cache is, why it grows with context and users, why it limits throughput; one picture of prefill and decode]

---

###### Motivation

# KV bytes per token

[TBD: table of bytes per token for several models and precisions (source: model configs, formula in GLOSSARY.md)]

---

###### Memory layout

# PagedAttention

[TBD: blocks and block table, fragmentation before and after (vLLM paper)]

---

###### Reuse

# RadixAttention and prefix caching

[TBD: radix tree of prefixes, hit rate, when it helps; our +9 points result as a link to the evidence slide]

---

###### Fewer KV heads

# GQA, MQA, MLA

[TBD: comparison table: heads, KV size relative to MHA, quality cost]

---

###### Fewer tokens

# Sliding window

[TBD: window size, which models use it, what it forgets]

---

###### Smaller numbers

# FP8, INT4, KIVI

[TBD: what is quantised (keys, values), per-channel versus per-token, quality and memory results from the papers]

---

###### Other architectures

# Hybrid and linear attention

[TBD: layers with a fixed-size state instead of a KV cache; examples; trade-offs]

---

###### Eviction

# StreamingLLM

[TBD: attention sinks plus recent window; what it gives and what it cannot do]

---

###### Eviction

# H2O

[TBD: heavy hitters, the budget, results]

---

###### Eviction

# SnapKV

[TBD: selecting KV with an observation window at the end of the prompt, results]

---

###### Retrieval

# MagicPIG (LSH)

[TBD: sampling attention with locality-sensitive hashing, where the KV lives (CPU), results]

---

###### Tiered storage

# Offload: HiCache, LMCache, Mooncake, KVBM

[TBD: tiers (GPU, host, disk, remote), what each framework offers, how they connect to an engine]

---

###### Transfer

# KV transfer for prefill/decode split

[TBD: DistServe, Splitwise, NIXL: why KV moves between GPUs, the bandwidth it needs]

---

###### Routing

# KV-aware routing

[TBD: route a request to the replica that already holds its prefix; Dynamo router; the load trade-off]

---

###### Beyond text

# Multimodal KV

[TBD: image and video tokens in the KV cache, caching by content hash, size of the problem]

---

###### Security

# Prefix-cache side channels

[TBD: timing leaks a cached prefix; attack in the papers; mitigations]

---

###### Comparison

# Frameworks compared

[TBD: table: vLLM, SGLang, TensorRT-LLM, Dynamo against paging, prefix reuse, offload, transfer, routing; read from the docs, mark the version]

---

###### Evidence

# Our own evidence

[TBD: what we measured: prefix cache, FP8 KV, HiCache 8 GB offload, prefill/decode split on L4 (negative); source: CHANGELOG.md, docs/notes]

---

###### Closing

# Open problems

[TBD: three open problems, each tied to a technique above]

---

###### Closing

# Summary

[TBD: the map of techniques in one picture or table: what each saves, what it costs]

---

###### Closing

# References

[TBD: numbered list of papers and docs used on the slides, each with title, venue, year, link]

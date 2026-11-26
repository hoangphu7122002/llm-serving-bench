---
marp: true
theme: momos
title: Mini-project introduction (08/11)
paginate: true
size: 16:9
---
<!-- _class: warm -->

###### Big Data · LLM serving

# Serving an LLM to many users on cheap GPUs, without breaking latency

<div class="cols fixed" style="--left:780px">
<div class="col lead">

A company hands us **Qwen3-4B-Instruct-2507** for an internal assistant. How many **NVIDIA L4** GPUs does it need?

- **Prefill** reads the whole prompt (compute-bound); **decode** writes tokens one by one (memory-bound)
- Three latency targets for the first token: strict 0.5 s, standard 1 s, relaxed 2 s

<p class="small"><strong>Group Rename</strong> (1 member)<br>Nguyễn Đắc Hoàng Phú · 2670352</p>

</div>
<figure>
<img src="../report/figures/system/fig-sys-overview-color.png" alt="System overview in three groups: clients, a gateway with slots and a batch API, and GPU pools on Modal, with a scaler and metrics below" width="1000">
<figcaption>The system we built, in three groups</figcaption>
</figure>
</div>
</div>

<!--
A company gives us a 4-billion-parameter model for an internal assistant and asks how many L4 GPUs it needs. LLM serving is expensive because every active user keeps a KV cache on the GPU, and each request has two phases: prefill reads the whole prompt and is compute-bound, decode writes the answer token by token and is memory-bound. We judge quality with three latency targets for the first token: strict 0.5 s, standard 1 s, relaxed 2 s. The figure shows the system we built in three groups: clients, a gateway with its shared state, and the GPU pools on Modal; the scaler and metrics sit below. The question for the whole project is practical: for a real assistant workload, how many users fit on one L4 at each target, and what system serves them in practice.
-->

---

###### Data sources

# 49.1 M real requests, three public traces

<div class="cards">
<div class="card cream">

### Volume

49.1 M requests, 93 B tokens, 353 MB Parquet

</div>
<div class="card sage">

### Variety

Prompt median 340 to 1,930 tokens, p99 up to 7.7k, max 126k

</div>
<div class="card blue">

### Velocity

Peak hour 1.7 to 19.9 × the mean, bursty (CV above 1)

</div>
<div class="card red">

### Veracity

No think time, token counts only: modelled

</div>
</div>

<div class="figs">
<figure>
<img src="../../results/traces/fig_lengths_cdf.png" alt="Cumulative distribution of prompt lengths for the three traces, showing a long tail" width="825" height="300">
<figcaption>Prompt length: a long tail</figcaption>
</figure>
<figure>
<img src="../../results/traces/fig_arrivals.png" alt="Requests per minute over the day for the three traces, showing bursts" width="700" height="300">
<figcaption>Requests per minute: bursts</figcaption>
</figure>
</div>

**Azure conversation 27.3 M · Azure code 16.8 M · BurstGPT 5.0 M · queries compared in DuckDB, Polars, PySpark**

<!--
Real traffic is not uniform. We use three public traces: Azure conversation with 27.3 million requests, Azure code with 16.8 million, and BurstGPT with 5.0 million, 49.1 million requests and 93 billion tokens in a 353 MB Parquet file. Volume: tens of millions of rows. Variety: prompt length has a median of 340 to 1,930 tokens depending on the trace, but a long tail up to 126 thousand tokens. Velocity: the busiest hour is 1.7 to 19.9 times the mean, and arrivals are bursty, with an inter-arrival coefficient of variation above 1. Veracity: the traces hold token counts and timestamps but no text and no user think time, so think time is modelled. Note for questions: BurstGPT timestamps are whole seconds, so part of its very high burstiness figure comes from timestamp resolution. We also ran the same queries in DuckDB, Polars and PySpark on all 49 million rows to choose the tool with measured numbers.
-->

---
<!-- _class: warm -->

###### Problems

# Five questions and a first answer

<div class="cols fixed" style="--left:1000px">
<ol>
<li>Is the workload prefill-heavy or decode-heavy, and how does that change over the day?</li>
<li>How many users does one L4 hold at each latency target, and how close is the paper model?</li>
<li>Which techniques and engine add the most users without hurting quality?</li>
<li>With 2 to 4 L4: many 4B replicas or one 30B-A3B MoE? What does multi-LoRA cost?</li>
<li>Can a gateway with serverless autoscaling keep the target at near-zero idle cost?</li>
</ol>
<div class="col">
<div class="stat">
<p class="label">First answer</p>
<p class="fig">~225 users</p>
<p class="reading">on one L4 at the standard tier (FP8 configuration, 3 seeds, borderline)</p>
</div>
<div class="card sage roomy">

### Strict is never met

29 % of prompts exceed 3,000 tokens: their prefill alone passes 0.5 s

</div>
</div>
</div>

<div class="pills">
<span>Trace analysis</span>
<span>Paper model</span>
<span>Simulated users</span>
<span class="hl">Real GPU measurements</span>
</div>

<!--
These are the five questions of the project. One: is the workload prefill-heavy or decode-heavy and how does that change over the day. Two: how many users does one L4 hold at each latency target, and how close does a paper model get. Three: which techniques and which engine add the most users without hurting quality. Four: with two to four L4s, many 4B replicas or one 30B mixture-of-experts model, and what does multi-LoRA cost. Five: can a gateway with serverless autoscaling keep the latency target at near-zero idle cost. The method is trace analysis, a paper model with roofline and Little's law, simulated users with think time, and measurements on real GPUs. A first answer already exists: one L4 serves about 225 simulated users at the standard target with an FP8 configuration and three seeds, which is borderline against our pass rule. The strict target is never met, because 29 percent of prompts exceed 3,000 tokens and their prefill alone takes longer than 0.5 seconds.
-->

---

###### Request

# Access to HPC Lab GPUs

<div class="cols fixed gap-md" style="--left:840px">
<div class="card cream big">

### What we ask

- A node with **2 or more NVLink GPUs** (A100, H100 or L40S)
- About **40 to 60 GPU-hours**, 09/11 to 29/11, in short batches
- SSH, Slurm or containers; internet for models; 200 GB disk
- In return: reproducible scripts and a results report for the lab

</div>
<div class="col-tight">

### What it lets us test

<div class="tiles">
<p class="tile sage">KV cache offload to host memory on larger GPUs</p>
<p class="tile blue">Prefill/decode split with fast links (it failed on L4: one prefill queue)</p>
<p class="tile red">TensorRT-LLM against vLLM and SGLang</p>
<p class="tile cream">Final SLO and users-per-GPU run on high-end hardware</p>
</div>

</div>
</div>

> Today we are limited to L4 GPUs and about 24 USD of cloud credit

<!--
This is a request, not a result. So far every measurement ran on NVIDIA L4 GPUs paid with cloud credit, and about 24 USD are left. Some of our questions need better hardware. We ask HPC Lab for a node with two or more GPUs connected by NVLink, for example A100, H100 or L40S, and about 40 to 60 GPU-hours between 9 and 29 November, in short batches, through SSH, Slurm or containers, with internet access to download models and about 200 GB of disk. With it we can test KV cache offload to host memory on larger GPUs, prefill and decode disaggregation over NVLink, which failed on L4 over PCIe, TensorRT-LLM against vLLM and SGLang, and a final capacity run on high-end hardware. In return we give the lab our reproducible scripts, data and a results report.
-->

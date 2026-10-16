# 31 — System design v1: diagrams (Mermaid)

Companion of [note 30](30-system-design-v1.md): the same design drawn as architecture and flow diagrams. Every number comes from note 30 (measured runs or marked assumptions). Scope: one region, a fixed fleet of K x L4 GPUs from the company, one container and one engine per service.
Legend used below: solid arrow = request or data path, dashed arrow = control or on-demand path, `(assumed)` = not measured yet.

## 1. Architecture: components

```mermaid
flowchart LR
    U["Users<br/>IDE, chat, file search"]

    subgraph RA["Region A (the one region we design)"]
        direction LR
        subgraph GW["Gateway, 2+ copies, stateless"]
            direction TB
            G1["1 Auth: API key to department"]
            G2["2 Rate limit: fair share, chat before batch"]
            G3["3 Bounded queue, wait up to 30 s"]
            G4["4 Router: by model, length-aware for LLM"]
            G5["5 Measure TTFT, TPOT, queue wait"]
            G1 --> G2 --> G3 --> G4
            G4 -.-> G5
        end
        CTRL["Controller, one copy<br/>in-flight, queue age, SLO attainment"]
        PROM[("Prometheus<br/>/metrics and alerts")]

        subgraph POOLS["Service pools, one container image each"]
            direction TB
            LLM["LLM pool<br/>SGLang, Qwen3-4B FP8<br/>long and short replicas"]
            EMB["Embedding pool<br/>own container<br/>Qwen3-Embedding-0.6B"]
            VLM["VLM pool, on demand<br/>vLLM, Qwen3-VL-4B FP8"]
        end
        FLEET[["Fixed fleet: K x L4<br/>N+1 spare"]]
    end
    RB["Region B (DR)<br/>described only, symbolic"]

    U -->|"HTTPS, SSE"| G1
    G4 -->|"text"| LLM
    G4 -->|"embedding"| EMB
    G4 -.->|"images"| VLM
    G5 --> PROM
    PROM -.-> CTRL
    G3 -.->|"in-flight, queue age"| CTRL
    CTRL -.->|"start, drain, lend, return"| POOLS
    LLM --> FLEET
    EMB --> FLEET
    VLM -.-> FLEET
    FLEET -.->|"disaster recovery"| RB
```

## 2. Request path: chat request, normal case

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant GW as Gateway
    participant R as LLM replica
    C->>GW: POST chat completion, stream=true, API key
    GW->>GW: key to department, fair-share check passes
    GW->>GW: queue is empty, no wait
    GW->>GW: length-aware: prompt under 3000 tokens, short group, least loaded
    GW->>R: forward request
    R-->>GW: first token (TTFT target 1 s at standard)
    GW-->>C: SSE token stream
    loop every token (TPOT target 50 ms)
        R-->>GW: token
        GW-->>C: token
    end
    R-->>GW: finish_reason stop
    GW-->>C: end of stream
    GW->>GW: record TTFT, TPOT, queue wait for the SLO window
```

## 3. Request path: queue, rate limit and overload

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant GW as Gateway
    participant Q as Bounded queue
    participant R as Replica
    C->>GW: request
    alt department over its fair share while contended
        GW-->>C: 429 + Retry-After + RateLimit headers
        Note over C: UI shows "retry in X s", SDK retries with jitter
    else capacity available
        GW->>R: forward at once
    else all replicas full
        GW->>Q: enqueue (chat before batch)
        GW-->>C: SSE status queued, keep-alive pings
        alt a slot frees within 30 s
            Q->>R: dispatch oldest request
            R-->>C: tokens stream
        else wait exceeds 30 s and fleet is full
            GW->>R: serve at the relaxed tier if a replica exists
            Note over GW,C: or answer 503 + Retry-After
        end
    end
```

## 4. Gateway pipeline (decision flow)

```mermaid
flowchart TD
    A["Request arrives"] --> B{"Valid API key?"}
    B -- no --> B1["401"]
    B -- yes --> C{"Department over fair share<br/>and system contended?"}
    C -- yes --> C1["429 + Retry-After"]
    C -- no --> D{"Which model name?"}
    D -- "LLM" --> E{"Prompt at least 3000 tokens?"}
    E -- yes --> E1["long group"]
    E -- no --> E2["short group"]
    D -- "embedding" --> F["embedding pool"]
    D -- "image" --> G["VLM pool"]
    E1 --> H{"A replica below its in-flight cap?"}
    E2 --> H
    F --> H
    G --> H2{"VLM running?"}
    H2 -- no --> H3["ask controller to start it<br/>SSE status starting, about 3 min (assumed)"]
    H2 -- yes --> H
    H3 --> Q
    H -- yes --> I["send to the least loaded replica"]
    H -- no --> Q["enqueue, wait up to 30 s"]
    Q --> J{"Slot freed in time?"}
    J -- yes --> I
    J -- no --> K{"Fleet full?"}
    K -- yes --> K1["relaxed tier, or 503 + Retry-After"]
    K -- no --> K2["503 + Retry-After"]
    I --> L["stream tokens, measure TTFT and TPOT"]
```

## 5. Replica lifecycle and scaling rules

```mermaid
stateDiagram-v2
    [*] --> Stopped
    Stopped --> Starting: in-flight above 70 percent of the edge for 60 s,<br/>or queue wait p50 above 5 s
    Starting --> Ready: health check passes (about 3 min, assumed)
    Starting --> Stopped: start failed, controller retries on another GPU
    Ready --> Draining: below the down threshold and queue empty for 10 min
    Draining --> Stopped: in-flight finished or 120 s passed
    Ready --> Failed: two health checks missed
    Failed --> Stopped: removed from the router
    note right of Ready
        LLM states: 1, 2 or 4 replicas only
        down: 4 to 2 below 300 users, 2 to 1 below 100 users
        edges 225, 640, 1200 users
    end note
```

## 6. Autoscaling controller loop

```mermaid
flowchart TD
    T["Every 10 s: read in-flight per group,<br/>age of the oldest queued request,<br/>SLO attainment of the last 5 min"] --> U{"in-flight above 70 percent of the<br/>edge for 60 s, or queue wait p50 above 5 s?"}
    U -- yes --> V["pick the smallest state that fits:<br/>1, 2 or 4 replicas, jump straight to it"]
    V --> W["start replicas in parallel"]
    U -- no --> X{"below down threshold<br/>and queue empty for 10 min?"}
    X -- yes --> Y["drain one state down, never below N+1 headroom"]
    X -- no --> Z["no change"]
    W --> T
    Y --> T
    Z --> T
```

## 7. GPU allocation by fleet size K

```mermaid
flowchart LR
    subgraph K1["K = 1"]
        K1a["GPU 1: LLM + embedding queries"]
    end
    subgraph K2["K = 2"]
        K2a["GPU 1: LLM long + embedding"]
        K2b["GPU 2: LLM short + embedding"]
    end
    subgraph K3["K = 3 (3 replicas not measured)"]
        K3a["GPU 1: LLM"]
        K3b["GPU 2: LLM"]
        K3c["GPU 3: LLM, or VLM when images arrive"]
    end
    subgraph K4["K = 4"]
        K4a["GPU 1: long"]
        K4b["GPU 2: long"]
        K4c["GPU 3: short"]
        K4d["GPU 4: short, or VLM while images are served"]
    end
    subgraph K5["K = 5 or more"]
        K5a["LLM: K minus 1 replicas"]
        K5b["last GPU: VLM on demand, off-peak indexing, N+1 spare"]
    end
```

## 8. VLM on demand: borrow and return a GPU

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant GW as Gateway
    participant CT as Controller
    participant L as LLM pool
    participant V as VLM pool
    C->>GW: chat request with an image
    GW->>V: is a VLM replica ready?
    V-->>GW: no
    GW-->>C: SSE status starting, estimated_time about 3 min (assumed)
    GW->>CT: need a VLM replica
    CT->>L: drain one LLM replica, keep at least K minus 1
    L-->>CT: GPU released
    CT->>V: start vLLM on that GPU
    V-->>GW: health OK
    GW->>V: forward the request
    V-->>C: tokens stream
    Note over V: idle for 10 minutes
    CT->>V: stop
    CT->>L: start an LLM replica on the freed GPU
```

## 9. Embedding: query path and bulk indexing path

```mermaid
flowchart LR
    subgraph Q["Query path, latency sensitive, p95 under 100 ms"]
        direction LR
        Q1["RAG question or file search"] --> Q2["Gateway: rate limit about 1 call/s per GPU"]
        Q2 --> Q3["Embedding container shares an LLM GPU (K up to 3)<br/>or has its own GPU (K from 4)"]
    end
    subgraph I["Indexing path, throughput sensitive, background"]
        direction LR
        I1["Changed files: chunk by syntax,<br/>skip chunks already cached by content hash"] --> I2{"Large corpus?"}
        I2 -- "no, a few files" --> Q2
        I2 -- "yes" --> I3["Controller lends one GPU off-peak<br/>low priority, checkpoint per chunk"]
        I3 --> I4["Embedding on its own GPU:<br/>about 36k tokens/s, 51 M tokens in about 24 min"]
    end
    Q3 --> V[("Vector store<br/>outside this design")]
    I4 --> V
```

## 10. Failure handling

```mermaid
flowchart TD
    F0["Replica problem"] --> F1{"What happened?"}
    F1 -- "health check fails twice" --> F2["router removes the replica, controller starts a new one"]
    F1 -- "request fails before the first token" --> F3["gateway retries on another replica<br/>the user sees nothing"]
    F1 -- "stream breaks after tokens were sent" --> F4["end of stream with finish_reason error<br/>UI shows a Regenerate button"]
    F1 -- "tool-calling request" --> F5["retry only with an idempotency key"]
    F2 --> F6["N+1 spare keeps capacity while the new replica starts"]
```

## 11. Rolling update with drain (canary is optional, later)

```mermaid
sequenceDiagram
    autonumber
    participant CT as Controller
    participant N as New replica
    participant O as Old replica
    participant GW as Gateway
    CT->>N: start with the new model or config
    N-->>CT: health OK
    CT->>GW: add N to the pool
    CT->>GW: stop sending new requests to O
    Note over O: drain, wait up to 120 s
    O-->>CT: in-flight finished
    CT->>O: stop
    Note over CT: never go below N+1 headroom, repeat per replica
```

## 12. Monitoring and alerts

```mermaid
flowchart LR
    GW["Gateway: TTFT, TPOT, queue wait, status per request"] --> W["SLO attainment, 5 min window<br/>per tier and per class"]
    ENG["Engines: /metrics<br/>KV usage, running and waiting requests"] --> P[("Prometheus")]
    W --> P
    P --> A1["standard below 0.90 for 5 min"]
    P --> A2["queue wait reaches 30 s"]
    P --> A3["503 rate above 1 percent"]
    P --> A4["a replica fails /health"]
    P --> A5["embedding p95 above 100 ms"]
    P -.-> CT["Controller: secondary autoscale signal"]
```

## 13. Disaster recovery (symbolic)

```mermaid
flowchart LR
    subgraph A["Region A: the designed and measured region"]
        A1["Gateway x2"] --> A2["Pools on K x L4 with N+1"]
    end
    subgraph B["Region B: described only"]
        B1["Same images, weights copied, warm replica optional"]
    end
    DNS["Global traffic switch (DNS or load balancer)"] --> A1
    DNS -.->|"on regional failure"| B1
    A2 -.->|"weights and config in sync"| B1
    X["Out of scope for v1: platform-wide outage, second GPU provider"]:::note
    classDef note fill:#fff7e0,stroke:#d9a400,stroke-dasharray: 4 3;
```

## Where the numbers come from
LLM edges 225 / 640 / 1200 users at standard (1, 2, 4 x L4, 3 seeds; notes 15, 16, 18); embedding sharing a GPU up to about 1 call/s (25a to 25g); embedding alone about 36k tokens/s (28a, 28b); VLM images 300 to 400 users (27a, 27b); admission control that rejected at once was worse (18n). Assumed, not measured: replica start time of about 3 minutes, 3 GPUs and 5 or more GPUs, queue behaviour with real clients.

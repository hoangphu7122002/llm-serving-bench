# GPU session 20261015-2235_session25c_one-l4-embed-vlm-sidecar

Code: `867e301`

## Steps

```
record ok 21 s
validate ok 2214 s
```

## Probe (F6): not run

## Quality (F7): not run

## Capacity (F8): not run

## Final configuration: 1 levels (U = 225..225), 3 repeats each (seeds 1, 2, 3), real think time

attainment = share of requests meeting the tier's SLO. A repeat = the same load with another seed (another request stream), so the spread over the repeats is the measurement noise. mean ± sd uses the sample sd (n − 1). **Capacity edge rule:** a tier's edge HOLDS at a level when mean − sd >= 0.90, else it FAILS (a single repeat has no sd: judged on the mean, marked).

status: ok

### Attainment per tier (mean ± sd over the repeats)

| U | tier | repeats | mean ± sd | reject rate | min | max | capacity edge |
|---|---|---|---|---|---|---|---|
| 225 | strict | 3 | 0.246 ± 0.004 | 0.000 ± 0.000 | 0.241 | 0.248 | fails |
| 225 | standard | 3 | 0.508 ± 0.028 | 0.000 ± 0.000 | 0.476 | 0.525 | fails |
| 225 | relaxed | 3 | 0.844 ± 0.042 | 0.000 ± 0.000 | 0.796 | 0.874 | fails |

reject rate = share of requests refused with 503 by admission control; they count as FAILED in the attainment (denominator = every request sent). The attainment of admitted requests alone is never a verdict.

### Capacity edge per tier

| tier | largest U that holds | next U (fails) |
|---|---|---|
| strict | – | 225 |
| standard | – | 225 |
| relaxed | – | 225 |

### Attainment per class (mean ± sd over the repeats)

class attainment = share of that class's requests meeting the tier's SLO (failures = misses)

| U | tier | chat | rag | code |
|---|---|---|---|---|
| 225 | strict | 0.246 ± 0.013 | 0.202 ± 0.022 | 0.293 ± 0.058 |
| 225 | standard | 0.495 ± 0.025 | 0.472 ± 0.108 | 0.585 ± 0.101 |
| 225 | relaxed | 0.833 ± 0.023 | 0.826 ± 0.109 | 0.896 ± 0.047 |

### Every repeat

| U | seed | strict | standard | relaxed | reject rate | n | client lag p99 ms |
|---|---|---|---|---|---|---|---|
| 225 | 1 | 0.24105011933174225 | 0.5250596658711217 | 0.8735083532219571 | 0.000 | 419 | 4.04 |
| 225 | 2 | 0.24731182795698925 | 0.47580645161290325 | 0.7956989247311828 | 0.000 | 372 | 5.67 |
| 225 | 3 | 0.2484472049689441 | 0.5217391304347826 | 0.8633540372670807 | 0.000 | 322 | 3.0 |

### Sidecar on the same GPU (note 26)

per level: the LLM's standard attainment next to the sidecar's call latency (calls sent in the LLM window). Owner's criteria: LLM standard drops <= 0.02 vs the same level without the sidecar (24a: U=225 0.906 ± 0.017) and sidecar p95 <= 100 ms.

VLM sidecar: LLM standard drops <= 0.02 vs the embedding-only run (25a: U=225 0.904 ± 0.019), embedding p95 still <= 100 ms, VLM attainment (TTFT <= 2 s and TPOT <= 50 ms) >= 0.90.

| level | sidecar | calls/s | LLM standard | n | failed | p50 ms | p95 ms | p99 ms | VLM TTFT p95 ms | VLM TPOT p95 ms | VLM attainment | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rep1_U=225 | qwen3-embedding-0.6b | 0.2 | 0.5250596658711217 | 131 | 0 | 63.7 | 75.9 | 265.0 | – | – | – | pass |
| rep1_U=225 | qwen3-vl-4b-fp8 | 0.05 | 0.5250596658711217 | 28 | 0 | – | – | – | 734.6 | 61.0 | 0.25 | fail |
| rep2_U=225 | qwen3-embedding-0.6b | 0.2 | 0.47580645161290325 | 109 | 0 | 63.8 | 73.0 | 76.4 | – | – | – | pass |
| rep2_U=225 | qwen3-vl-4b-fp8 | 0.05 | 0.47580645161290325 | 28 | 0 | – | – | – | 725.5 | 57.6 | 0.321 | fail |
| rep3_U=225 | qwen3-embedding-0.6b | 0.2 | 0.5217391304347826 | 94 | 0 | 58.7 | 68.6 | 75.3 | – | – | – | pass |
| rep3_U=225 | qwen3-vl-4b-fp8 | 0.05 | 0.5217391304347826 | 28 | 0 | – | – | – | 710.0 | 58.7 | 0.179 | fail |

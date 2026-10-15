# GPU session 20261015-0910_session25a_one-l4-embed-sidecar

Code: `86f942b`

## Steps

```
record ok 23 s
validate ok 2137 s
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
| 225 | strict | 3 | 0.631 ± 0.022 | 0.000 ± 0.000 | 0.616 | 0.656 | fails |
| 225 | standard | 3 | 0.904 ± 0.020 | 0.000 ± 0.000 | 0.882 | 0.917 | fails |
| 225 | relaxed | 3 | 0.982 ± 0.017 | 0.000 ± 0.000 | 0.962 | 0.992 | holds |

reject rate = share of requests refused with 503 by admission control; they count as FAILED in the attainment (denominator = every request sent). The attainment of admitted requests alone is never a verdict.

### Capacity edge per tier

| tier | largest U that holds | next U (fails) |
|---|---|---|
| strict | – | 225 |
| standard | – | 225 |
| relaxed | 225 | – |

### Attainment per class (mean ± sd over the repeats)

class attainment = share of that class's requests meeting the tier's SLO (failures = misses)

| U | tier | chat | rag | code |
|---|---|---|---|---|
| 225 | strict | 0.665 ± 0.027 | 0.522 ± 0.084 | 0.668 ± 0.063 |
| 225 | standard | 0.881 ± 0.028 | 0.913 ± 0.016 | 0.954 ± 0.020 |
| 225 | relaxed | 0.968 ± 0.030 | 0.997 ± 0.005 | 1.000 ± 0.000 |

### Every repeat

| U | seed | strict | standard | relaxed | reject rate | n | client lag p99 ms |
|---|---|---|---|---|---|---|---|
| 225 | 1 | 0.6208530805687204 | 0.8815165876777251 | 0.9620853080568721 | 0.000 | 422 | 9.3 |
| 225 | 2 | 0.616 | 0.9173333333333333 | 0.992 | 0.000 | 375 | 5.68 |
| 225 | 3 | 0.6563467492260062 | 0.913312693498452 | 0.9907120743034056 | 0.000 | 323 | 7.84 |

### Sidecar on the same GPU (note 26)

per level: the LLM's standard attainment next to the sidecar's call latency (calls sent in the LLM window). Owner's criteria: LLM standard drops <= 0.02 vs the same level without the sidecar (24a: U=225 0.906 ± 0.017) and sidecar p95 <= 100 ms.

| level | sidecar | calls/s | LLM standard | n | failed | p50 ms | p95 ms | p99 ms | p95 verdict |
|---|---|---|---|---|---|---|---|---|---|
| rep1_U=225 | qwen3-embedding-0.6b | 0.2 | 0.8815165876777251 | 131 | 0 | 48.7 | 63.4 | 221.1 | pass |
| rep2_U=225 | qwen3-embedding-0.6b | 0.2 | 0.9173333333333333 | 109 | 0 | 48.7 | 54.4 | 64.8 | pass |
| rep3_U=225 | qwen3-embedding-0.6b | 0.2 | 0.913312693498452 | 94 | 0 | 48.3 | 54.5 | 59.0 | pass |

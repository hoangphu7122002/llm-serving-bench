# GPU session 20261015-2143_session25e_one-l4-embed-sidecar-2cps

Code: `5949715`

## Steps

```
record ok 20 s
validate ok 862 s
```

## Probe (F6): not run

## Quality (F7): not run

## Capacity (F8): not run

## Final configuration: 1 levels (U = 225..225), 1 repeats each (seeds 1), real think time

attainment = share of requests meeting the tier's SLO. A repeat = the same load with another seed (another request stream), so the spread over the repeats is the measurement noise. mean ± sd uses the sample sd (n − 1). **Capacity edge rule:** a tier's edge HOLDS at a level when mean − sd >= 0.90, else it FAILS (a single repeat has no sd: judged on the mean, marked).

status: ok

### Attainment per tier (mean ± sd over the repeats)

| U | tier | repeats | mean ± sd | reject rate | min | max | capacity edge |
|---|---|---|---|---|---|---|---|
| 225 | strict | 1 | 0.581 ± – | 0.000 ± – | 0.581 | 0.581 | fails (single run, no sd) |
| 225 | standard | 1 | 0.858 ± – | 0.000 ± – | 0.858 | 0.858 | fails (single run, no sd) |
| 225 | relaxed | 1 | 0.955 ± – | 0.000 ± – | 0.955 | 0.955 | holds (single run, no sd) |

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
| 225 | strict | 0.618 ± – | 0.509 ± – | 0.580 ± – |
| 225 | standard | 0.822 ± – | 0.871 ± – | 0.938 ± – |
| 225 | relaxed | 0.929 ± – | 0.983 ± – | 0.988 ± – |

### Every repeat

| U | seed | strict | standard | relaxed | reject rate | n | client lag p99 ms |
|---|---|---|---|---|---|---|---|
| 225 | 1 | 0.580568720379147 | 0.8578199052132701 | 0.9549763033175356 | 0.000 | 422 | 7.54 |

### Sidecar on the same GPU (note 26)

per level: the LLM's standard attainment next to the sidecar's call latency (calls sent in the LLM window). Owner's criteria: LLM standard drops <= 0.02 vs the same level without the sidecar (24a: U=225 0.906 ± 0.017) and sidecar p95 <= 100 ms.

| level | sidecar | calls/s | LLM standard | n | failed | p50 ms | p95 ms | p99 ms | p95 verdict |
|---|---|---|---|---|---|---|---|---|---|
| rep1_U=225 | qwen3-embedding-0.6b | 2.0 | 0.8578199052132701 | 1193 | 0 | 47.2 | 80.9 | 603.9 | pass |

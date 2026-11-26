# src/serve — the serving endpoint (llm-endpoint)

A stateless, OpenAI-style API in front of GPU model pools (LLM, embedding, VLM). What the callers see is one base
URL; what it does behind it: authenticate a department, share the fleet fairly, queue a request for a slot with a
deadline (never inside the engine pool), stream the answer, measure TTFT / TPOT, and let a scaler add or remove
replicas. Design and numbers: [`docs/notes/33-system-design-v2-proxy.md`](../../docs/notes/33-system-design-v2-proxy.md)
(+ spike results in notes 35, 36, 38).

```
client ──► serve/apps/gateway (HTTP, SSE) ──► core/gateway (the use case) ──ports──► adapters ──► Modal / AWS / Redis / ...
```

Pictures (AWS diagram style, colour; each has a `-bw` twin; `make serve-figs` redraws them):

| Figure | What it shows |
|---|---|
| [overall, AWS](../../docs/serve/figures/serve-aws-color.png) | the serverless stack as applied: Function URLs, 5 Lambdas, DynamoDB, SQS + DLQ, S3, EventBridge, the Modal pool |
| [containers](../../docs/serve/figures/serve-stack-color.png) | `make serve-stack` / `serve-modal-up`: Redis, LocalStack, Prometheus, Alertmanager, scaler, fake engine or Modal |
| [one chat request](../../docs/serve/figures/serve-chat-color.png) | the gateway code path with 401 / 404 / 429 / 503, streaming and the `finally` |
| [batch](../../docs/serve/figures/serve-batch-color.png) | files, tasks, worker, retries, DLQ alarm, sweeper, batch status |
| [scaling](../../docs/serve/figures/serve-scaling-color.png) | alert-driven loop (containers) and scheduled tick (AWS) setting Modal replicas |
| [deploy](../../docs/serve/figures/serve-deploy-color.png) | where each piece runs in the four ways to start the endpoint |
| [trust](../../docs/serve/figures/serve-trust-color.png) | public URLs + API keys, proxy token, SSM token, IAM roles, private bucket, where secrets live |
| [ports and adapters](../../docs/serve/figures/serve-ports-color.png) | each core port and its memory / containers / AWS adapter; AwsScaler is code only |

| Folder | What | May import |
|---|---|---|
| [`src/serve/core/`](core) | the rules: routing, fair share, slot ledger, SLO, scaling, batch policy, the gateway use case, and the **ports** | standard library only |
| [`src/serve/adapters/`](adapters) | everything that touches the outside: HTTP to a pool, Redis, SQS, S3, Modal and AWS scalers, Prometheus, in-memory stores | core + any library |
| [`src/serve/apps/`](apps) | the entrypoints that choose adapters and start something: `gateway` (today), `scaler`, `batch_api`, `batch_worker` (planned) | core + adapters |

**No vendor lock-in** means: a vendor SDK (`modal`, `boto3`, `redis`, ...) appears only inside `src/serve/adapters/`;
`tests/serve/test_architecture.py` fails the build otherwise. Moving a pool from Modal to AWS = a new adapter and a new line
in the composition root, not a change in `core/`.

Its own venv (`.venv-serve`), apart from the root uv project; run every command from the repo root
(targets in [`docker/serve.mk`](../../docker/serve.mk)):

```bash
make serve-setup        # once: .venv-serve with the test dependencies
make serve-test         # 190 tests + 22 skipped (real-server cases), ~10 s, no Docker
make serve-stack        # the whole endpoint in Docker on a fake engine (gateway :18080, Batch API :18081, scaler :18090)
make serve-e2e          # stack + scripts/serve/smoke.py + stack down (~3 min)
make serve-chaos        # failure checks on the running stack: scale down, gateway restart, worker killed, engine down, stuck batch (~9 min)
make serve-rules        # promtool test of the alert rules + amtool check of Alertmanager (needs Docker)
make serve-integration  # same contract tests against real Redis + LocalStack (needs Docker), ~30 s
make serve-dev          # a gateway on :8080 answering from a fake pool
curl -N localhost:8080/v1/chat/completions -H 'Authorization: Bearer sk-dev-sales' \
     -d '{"model":"qwen3-4b","stream":true,"messages":[{"role":"user","content":"hi"}]}'
```
Start reading at [`docs/serve/structure.md`](../../docs/serve/structure.md) and
[`docs/serve/GLOSSARY.md`](../../docs/serve/GLOSSARY.md); rules for agents: [`docs/serve/AGENTS.md`](../../docs/serve/AGENTS.md).

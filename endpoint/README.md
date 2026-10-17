# llm-endpoint

A stateless, OpenAI-style API in front of GPU model pools (LLM, embedding, VLM). What the callers see is one base
URL; what it does behind it: authenticate a department, share the fleet fairly, queue a request for a slot with a
deadline (never inside the engine pool), stream the answer, measure TTFT / TPOT, and let a scaler add or remove
replicas. Design and numbers: [`../docs/notes/33-system-design-v2-proxy.md`](../docs/notes/33-system-design-v2-proxy.md)
(+ spike results in notes 35, 36, 38).

```
client ──► apps/gateway (HTTP, SSE) ──► core/gateway (the use case) ──ports──► adapters ──► Modal / AWS / Redis / ...
```

| Folder | What | May import |
|---|---|---|
| [`src/core/`](src/core) | the rules: routing, fair share, slot ledger, SLO, scaling, batch policy, the gateway use case, and the **ports** | standard library only |
| [`src/adapters/`](src/adapters) | everything that touches the outside: HTTP to a pool, Redis, SQS, S3, Modal and AWS scalers, Prometheus, in-memory stores | core + any library |
| [`src/apps/`](src/apps) | the entrypoints that choose adapters and start something: `gateway` (today), `scaler`, `batch_api`, `batch_worker` (planned) | core + adapters |

**No vendor lock-in** means: a vendor SDK (`modal`, `boto3`, `redis`, ...) appears only inside `src/adapters/`;
`tests/test_architecture.py` fails the build otherwise. Moving a pool from Modal to AWS = a new adapter and a new line
in the composition root, not a change in `core/`.

```bash
make setup   # once: a .venv with the test dependencies
make test    # 84 tests + 13 skipped (real-server cases), ~4 s, no Docker
make stack        # the whole endpoint in Docker on a fake engine (gateway :18080, Batch API :18081, scaler :18090)
make e2e          # stack + scripts/smoke.py + stack down (~3 min)
make chaos        # failure checks on the running stack: scale down, gateway restart, worker killed, engine down, stuck batch (~9 min)
make rules        # promtool test of the alert rules + amtool check of Alertmanager (needs Docker)
make integration  # same contract tests against real Redis + LocalStack (needs Docker), ~30 s
make dev     # a gateway on :8080 answering from a fake pool
curl -N localhost:8080/v1/chat/completions -H 'Authorization: Bearer sk-dev-sales' \
     -d '{"model":"qwen3-4b","stream":true,"messages":[{"role":"user","content":"hi"}]}'
```
Start reading at [`docs/structure.md`](docs/structure.md) and [`GLOSSARY.md`](GLOSSARY.md).

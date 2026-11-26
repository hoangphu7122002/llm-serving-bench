# ADR-0003: A pool is a URL; the platform is only the scaler

**Status:** accepted (2026-10-17). Evidence: notes 35, 36, 38.
**Decision.** The gateway reaches a pool through one base URL and the OpenAI-compatible API (`HttpUpstream`), whatever
hosts it. How replicas are added is the `Scaler` port (`ModalScaler` now; AWS, Kubernetes later).
**Measured on Modal (CPU fake engine and real SGLang on 1 x L4):** a request older than ~150 s gets HTTP 303
(follow redirects); the entry path adds 0.13 s (same region) to 0.5 s (cross region) to TTFT and nothing to TPOT; the GPU
region is not pinned unless asked; `min_containers` takes effect at once but a replica answers only after the engine's
start-up (~2-4 min); capacity must be written for ready replicas only.
**Consequences.** `HttpUpstream` follows redirects and has long read timeouts; the scaler writes `capacity` from
ready replicas; every pool definition pins a region.

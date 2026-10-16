"""Load of a sidecar model that shares the LLM's GPU (plan param VALIDATE_SIDECAR, note 26).

The sidecar engines themselves are plain Engine objects started by cli.run BEFORE the LLM engine; this
module drives their traffic during every measured level, in its own thread + event loop so the LLM load
generator's code path stays as it was:

    with EmbedLoad(sidecar.base_url, texts, rate_per_s=2.0, seed=1) as load:
        ... the LLM level runs ...
    embed_summary(load.calls, window_start, window_end)      (measure/domain/embed.py)

kind "embedding": open-loop Poisson POST /v1/embeddings (SGLang --is-embedding).
kind "vlm" (a rarely used vision LLM, plans one-l4-embed-vlm-sidecar*): open-loop Poisson streamed chat
completions, each with ONE synthetic image + a short text (measure/domain/vlm.py), timed by the LLM's own
stream_chat → `calls` are RequestRecords (vlm_summary). LOADS maps a kind to its load class (same interface).

embed_closed_loop: the embedding probe (PROBE_MODE embedding, note 29): the embedding model ALONE, a level of
a closed-loop ladder of C clients (cli.probe --embedding).
"""

from __future__ import annotations

import asyncio
import itertools
import random
import threading
import time

import httpx

from measure.adapters.client import stream_chat
from measure.domain.embed import poisson_times, request_inputs
from measure.domain.vlm import mosaic_png, vlm_messages

TEXT_POOL = (
    64  # distinct inputs per sidecar; the sidecar runs with its radix cache off, so repeats are not hits
)
CALL_TIMEOUT_S = 30.0
VLM_TIMEOUT_S = 120.0  # one VLM answer: ~1000 image tokens of prefill + 300 streamed tokens
PROBE_TIMEOUT_S = 120.0  # embedding probe: a batch call queued behind C - 1 others at the top of the ladder


def embed_texts(prompts, n_tok: int, seed: int = 0, n: int = TEXT_POOL, klass: str = "rag") -> list[str]:
    """`n` texts of ~n_tok tokens from the load's own prompt builder: corpus documents (rag class), as a RAG
    service embeds chunks of them (the VLM's text part: klass "chat"); WordPrompts (dry run, tests) gives
    placeholder words."""
    rng = random.Random(seed)
    return [prompts.message(klass, n_tok, rng) for _ in range(n)]


async def embed_call(http: httpx.AsyncClient, text: str | list[str], model: str = "default") -> dict:
    """One /v1/embeddings call → {t_send (perf_counter s), latency_s, status}; errors never raise.
    `text` a list = one call embedding every item (ok only with one vector per item)."""
    t = time.perf_counter()
    want = len(text) if isinstance(text, list) else 1
    try:
        r = await http.post("/v1/embeddings", json={"model": model, "input": text})
        data = r.json().get("data") if r.status_code == 200 else None
        ok = data and len(data) == want and all(d.get("embedding") for d in data)
        status = "ok" if ok else f"http_{r.status_code}"
    except (httpx.HTTPError, ValueError) as e:
        status = type(e).__name__
    return {"t_send": t, "latency_s": time.perf_counter() - t, "status": status}


async def embed_closed_loop(
    base_url: str,
    concurrency: int,
    texts: list[str],
    inputs: int,
    warmup_s: float,
    measure_s: float,
    min_requests: int = 0,
    max_measure_s: float | None = None,
    start_spread_s: float = 0.0,
    timeout_s: float = PROBE_TIMEOUT_S,
) -> tuple[list[dict], dict]:
    """One level of the embedding probe (PROBE_MODE embedding, note 29): `concurrency` clients, each sends its
    next call (`inputs` texts, measure/domain/embed.py request_inputs) as soon as the last returned.
    The window [warmup_s, warmup_s + measure_s] is extended until min_requests calls ENDED in it, up to
    max_measure_s (default 4 x measure_s). → (every call, {window_start, window_end, window_s})."""
    calls: list[dict] = []
    stop = asyncio.Event()
    ids = itertools.count()
    limits = httpx.Limits(max_connections=concurrency + 8, max_keepalive_connections=concurrency + 8)
    async with httpx.AsyncClient(base_url=base_url, limits=limits, timeout=timeout_s) as http:

        async def client(k: int) -> None:
            await asyncio.sleep(start_spread_s * k / concurrency)
            while not stop.is_set():
                calls.append(await embed_call(http, request_inputs(texts, inputs, next(ids))))

        tasks = [asyncio.create_task(client(k)) for k in range(concurrency)]
        start = time.perf_counter() + warmup_s
        cap = max_measure_s if max_measure_s is not None else 4 * measure_s
        await asyncio.sleep(warmup_s + measure_s)
        while (
            sum(c["t_send"] + c["latency_s"] >= start for c in calls) < min_requests
            and time.perf_counter() - start < cap
        ):
            await asyncio.sleep(0.05)
        end = time.perf_counter()
        stop.set()
        await asyncio.gather(*tasks)  # calls in flight finish (they end after the window: not counted)
    return calls, {"window_start": start, "window_end": end, "window_s": end - start}


class EmbedLoad:
    """Open-loop Poisson embedding calls from __enter__ to __exit__ (own thread); `calls` holds every call."""

    timeout_s = CALL_TIMEOUT_S

    def __init__(self, base_url: str, texts: list[str], rate_per_s: float, seed: int = 0):
        if rate_per_s <= 0 or not texts:
            raise ValueError(f"EmbedLoad needs rate_per_s > 0 and texts, got {rate_per_s}, {len(texts)}")
        self.base_url, self.texts, self.rate, self.seed = base_url, texts, rate_per_s, seed
        self.calls: list = []
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop: asyncio.Event | None = None
        self._ready = threading.Event()
        self._thread = threading.Thread(target=lambda: asyncio.run(self._run()), daemon=True)

    async def _call(self, http: httpx.AsyncClient, i: int):
        return await embed_call(http, self.texts[i % len(self.texts)])

    async def _run(self) -> None:
        self._loop, self._stop = asyncio.get_running_loop(), asyncio.Event()
        self._ready.set()
        rng = random.Random(self.seed)
        tasks: list[asyncio.Task] = []
        async with httpx.AsyncClient(base_url=self.base_url, timeout=self.timeout_s) as http:
            t0 = time.perf_counter()
            for i, t in enumerate(poisson_times(self.rate, rng)):  # send times never wait for answers
                try:
                    await asyncio.wait_for(self._stop.wait(), max(0.0, t0 + t - time.perf_counter()))
                    break
                except TimeoutError:
                    pass
                tasks.append(asyncio.create_task(self._call(http, i)))
            # calls in flight at the end still count (their send time decides the window)
            self.calls = list(await asyncio.gather(*tasks))

    def __enter__(self) -> EmbedLoad:
        self._thread.start()
        self._ready.wait()
        return self

    def __exit__(self, *exc) -> None:
        if self._thread.is_alive():  # a crashed load thread has no loop left to stop
            self._loop.call_soon_threadsafe(self._stop.set)
        self._thread.join(timeout=self.timeout_s + 5)


class VlmLoad(EmbedLoad):
    """Open-loop Poisson VLM requests: request i = texts[i % len] + a mosaic image seeded by (seed, i), so no
    two requests of a run share pixels (no multimodal cache hit); exactly `max_tokens` streamed tokens
    (ignore_eos, as the LLM load). Each call → a RequestRecord (t_send, token_times, status)."""

    timeout_s = VLM_TIMEOUT_S

    def __init__(
        self,
        base_url: str,
        texts: list[str],
        rate_per_s: float,
        seed: int = 0,
        max_tokens: int = 300,
        image_px: int = 1024,
    ):
        super().__init__(base_url, texts, rate_per_s, seed)
        self.max_tokens, self.image_px = max_tokens, image_px

    async def _call(self, http: httpx.AsyncClient, i: int):
        png = await asyncio.to_thread(mosaic_png, self.image_px, self.seed * 1_000_003 + i)
        messages = vlm_messages(self.texts[i % len(self.texts)], png)
        record, _ = await stream_chat(http, "default", messages, self.max_tokens, timeout_s=self.timeout_s)
        return record


LOADS = {"embedding": EmbedLoad, "vlm": VlmLoad}  # kind → load class (note 26)

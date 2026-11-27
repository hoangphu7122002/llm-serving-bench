"""Async streaming client for OpenAI-compatible chat servers (SGLang, vLLM, TRT-LLM, Triton frontends).

Records the send time and the arrival time of every streamed content chunk on one monotonic clock.
Errors never raise: they come back as a RequestRecord with a non-"ok" status (counted by SLO attainment).
"""

from __future__ import annotations

import json
import time

import httpx

from shared.types import RequestRecord


def with_adapter(
    model: str, sampling: dict | None, adapter: str | None, style: str = "sampling"
) -> tuple[str, dict | None]:
    """(model, sampling) of a request that should run on LoRA `adapter` (None = the base model, unchanged).

    style "sampling" (SGLang): the adapter name goes in the sampling field `lora_path`, the model stays.
    style "model" (vLLM, OpenAI-compatible): the adapter name IS the request's `model`."""
    if adapter is None:
        return model, sampling
    if style == "sampling":
        return model, {**(sampling or {}), "lora_path": adapter}
    if style == "model":
        return adapter, sampling
    raise ValueError(f"unknown lora style {style!r} (sampling | model)")


def _stream_failure(chunk) -> str:
    """ "stream_error" / "abort" for an error object / finish_reason abort chunk, else ""."""
    if not isinstance(chunk, dict):
        return ""
    if "error" in chunk:
        return "stream_error"
    for choice in chunk.get("choices") or []:
        fin = choice.get("finish_reason")
        if fin == "abort" or (isinstance(fin, dict) and fin.get("type") == "abort"):
            return "abort"
    return ""


def router_replica(header: str | None) -> int:
    """Replica index of the replica router's x-router-replica header (gateway/proxy.py); -1 when absent."""
    try:
        return int(header) if header is not None else -1
    except ValueError:
        return -1


def retry_after_s(header: str | None) -> float:
    """Seconds of a Retry-After header (delta-seconds form); -1 when absent, negative or not a number."""
    try:
        value = float(header) if header is not None else -1.0
    except ValueError:  # the HTTP-date form: our gateway never sends it
        return -1.0
    return value if value >= 0 else -1.0


async def stream_chat(
    http: httpx.AsyncClient,
    model: str,
    messages: list[dict],
    max_tokens: int,
    sampling: dict | None = None,
    exact_length: bool = True,
    timeout_s: float = 300.0,
) -> tuple[RequestRecord, str]:
    """Send one chat request and stream the answer. Returns (record, answer text).

    exact_length asks the engine to ignore EOS so the answer has exactly max_tokens tokens,
    keeping output lengths equal to the workload spec (supported by SGLang and vLLM).
    """
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        **(sampling or {}),
    }
    if exact_length:
        body |= {"ignore_eos": True, "min_tokens": max_tokens}
    token_times: list[float] = []
    parts: list[str] = []
    cached = -1
    replica = -1
    failure = ""  # an in-stream error / abort: the HTTP status is 200 anyway (SGLang PD, note 18)
    t_send = time.perf_counter()
    try:
        async with http.stream("POST", "/v1/chat/completions", json=body, timeout=timeout_s) as resp:
            replica = router_replica(resp.headers.get("x-router-replica"))
            if resp.status_code != 200:
                await resp.aread()
                retry = retry_after_s(resp.headers.get("retry-after"))
                return RequestRecord(
                    t_send, (), in_tok=0, status=str(resp.status_code), retry_after_s=retry, replica=replica
                ), ""
            async for line in resp.aiter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                now = time.perf_counter()
                chunk = json.loads(line[6:])
                failure = failure or _stream_failure(chunk)
                details = (chunk.get("usage") or {}).get("prompt_tokens_details") or {}
                # SGLang --enable-cache-report · vLLM --enable-prompt-tokens-details
                if details.get("cached_tokens") is not None:
                    cached = details["cached_tokens"]
                for choice in chunk.get("choices", []):
                    content = choice.get("delta", {}).get("content")
                    if (
                        content is not None
                    ):  # "" still counts: a token can decode to an incomplete UTF-8 piece
                        token_times.append(now)
                        parts.append(content)
    except (httpx.HTTPError, TimeoutError) as e:
        record = RequestRecord(t_send, tuple(token_times), in_tok=0, status=type(e).__name__, replica=replica)
        return record, "".join(parts)
    status = failure or ("ok" if token_times else "empty")  # a 200 with no token at all is a failure too
    record = RequestRecord(
        t_send, tuple(token_times), in_tok=0, status=status, cached_tok=cached, replica=replica
    )
    return record, "".join(parts)


def adapter_sender(http: httpx.AsyncClient, exp: dict):
    """The load's `send(messages, max_tokens, adapter)`: a user's LoRA adapter goes into the request the way
    the engine wants it, `exp["lora"]["style"]`: "sampling" (default, SGLang `lora_path`) | "model" (vLLM)."""
    style = (exp.get("lora") or {}).get("style", "sampling")

    async def send(messages, max_tokens, adapter):
        model, sampling = with_adapter(
            exp.get("served_model", "default"), exp.get("sampling"), adapter, style
        )
        return await stream_chat(
            http, model=model, messages=messages, max_tokens=max_tokens, sampling=sampling
        )

    return send

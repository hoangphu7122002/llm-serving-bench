"""Streaming client: timestamps every token, reports errors as a status."""

import asyncio

import httpx
import pytest
from fake_llm import FakeLLM, VirtualClock

from measure.client import stream_chat

MSGS = [{"role": "user", "content": "hello"}]


def run(fake: FakeLLM, **kw):
    async def go():
        async with httpx.AsyncClient(transport=fake.transport(), base_url="http://fake") as http:
            return await stream_chat(
                http, model="m", messages=MSGS, max_tokens=kw.pop("max_tokens", 20), **kw
            )

    return asyncio.run(go())


def test_client_timestamps_tokens_so_ttft_and_tpot_match_the_server_delays(monkeypatch):
    from types import SimpleNamespace

    import measure.client as client
    from measure.metrics import tpot, ttft

    # virtual time: the fake server's delays move the client's clock, so the check is exact and a busy CPU
    # (real sleeps overshoot by tens of ms) cannot fail it
    clock = VirtualClock(1000.0)
    monkeypatch.setattr(client, "time", SimpleNamespace(perf_counter=clock.now))
    record, text = run(FakeLLM(prefill_s=0.10, decode_s=0.02, clock=clock), max_tokens=20)
    assert len(record.token_times) == 20 and record.t_send == 1000.0
    assert ttft(record) == pytest.approx(0.10, abs=1e-9)
    assert tpot(record) == pytest.approx(0.02, abs=1e-9)
    assert text.startswith("t0 t1 ")


def test_server_error_comes_back_as_a_failed_record_not_an_exception():
    record, text = run(FakeLLM(fail_with=503))
    assert (record.status, record.token_times, text) == ("503", (), "")


def test_client_asks_for_exact_length_and_streams_usage():
    fake = FakeLLM(prefill_s=0.0, decode_s=0.0)
    run(fake, max_tokens=7, sampling={"temperature": 0.7, "top_p": 0.8})
    sent = fake.requests[0]
    assert sent["stream"] and sent["ignore_eos"] and sent["min_tokens"] == 7 and sent["max_tokens"] == 7
    assert (sent["temperature"], sent["top_p"]) == (0.7, 0.8)  # production sampling, not greedy


def test_an_empty_content_chunk_still_counts_as_a_token():
    # a token can decode to "" (an incomplete UTF-8 byte sequence) — it is still one generated token
    class EmptyChunkLLM(FakeLLM):
        async def _stream(self, body):
            import json as _json

            for c in ["a", "", "b"]:
                yield f"data: {_json.dumps({'choices': [{'delta': {'content': c}}]})}\n\n".encode()
            yield b"data: [DONE]\n\n"

    record, text = run(EmptyChunkLLM(), max_tokens=3)
    assert len(record.token_times) == 3 and text == "ab"


def test_cached_prompt_tokens_from_the_usage_chunk_are_recorded():
    # SGLang with --enable-cache-report puts usage.prompt_tokens_details.cached_tokens in the last chunk
    record, _ = run(FakeLLM(prefill_s=0.0, decode_s=0.0, cached_tokens=120), max_tokens=3)
    assert record.cached_tok == 120
    record, _ = run(FakeLLM(prefill_s=0.0, decode_s=0.0), max_tokens=3)
    assert record.cached_tok == -1  # the engine did not report it


def test_the_replica_the_router_picked_is_recorded_from_its_response_header():
    # the replica router (gateway/proxy.py) answers with x-router-replica: per-replica prefix hit / attainment
    record, _ = run(FakeLLM(prefill_s=0.0, decode_s=0.0, headers={"x-router-replica": "1"}), max_tokens=2)
    assert record.replica == 1
    record, _ = run(FakeLLM(prefill_s=0.0, decode_s=0.0), max_tokens=2)
    assert record.replica == -1  # one engine, or a router that does not say (SGLang's own router)
    record, _ = run(FakeLLM(fail_with=503), max_tokens=2)
    assert record.replica == -1


# ---- LoRA adapter in the request: SGLang (sampling `lora_path`) vs vLLM (the request's `model`) ----------
def _send(fake: FakeLLM, adapter, style=None, sampling=None):
    from cli.run import _adapter_sender

    exp = {"sampling": sampling, **({"lora": {"n": 4, "dist": "zipf", "style": style}} if style else {})}

    async def go():
        async with httpx.AsyncClient(transport=fake.transport(), base_url="http://fake") as http:
            return await _adapter_sender(http, exp)(MSGS, 3, adapter)

    asyncio.run(go())
    return fake.requests[-1]


def test_sampling_style_sends_the_adapter_as_lora_path_and_keeps_the_model():
    body = _send(FakeLLM(prefill_s=0, decode_s=0), "a3", sampling={"temperature": 0})
    assert body["model"] == "default" and body["lora_path"] == "a3" and body["temperature"] == 0
    explicit = _send(FakeLLM(prefill_s=0, decode_s=0), "a3", style="sampling")
    assert explicit["model"] == "default" and explicit["lora_path"] == "a3"


def test_model_style_sends_the_adapter_as_the_model_and_no_lora_path():
    body = _send(FakeLLM(prefill_s=0, decode_s=0), "a3", style="model", sampling={"temperature": 0})
    assert body["model"] == "a3" and "lora_path" not in body and body["temperature"] == 0


def test_a_base_request_is_the_same_in_both_styles():
    for style in (None, "sampling", "model"):
        body = _send(FakeLLM(prefill_s=0, decode_s=0), None, style=style)
        assert body["model"] == "default" and "lora_path" not in body


def test_unknown_lora_style_is_rejected():
    from measure.client import with_adapter

    with pytest.raises(ValueError):
        with_adapter("default", None, "a0", "header")
    assert with_adapter("default", {"t": 1}, None, "model") == ("default", {"t": 1})


@pytest.mark.parametrize(
    ("how", "status"), [("error", "stream_error"), ("abort", "abort"), ("empty", "empty")]
)
def test_a_200_whose_stream_failed_or_has_no_token_is_a_failed_request(how, status):
    # SGLang PD reports a failed KV transfer inside the stream; HTTP stays 200 (note 18)
    record, _ = run(FakeLLM(prefill_s=0.0, abort_with=how), max_tokens=3)
    assert record.status == status and record.token_times == ()
